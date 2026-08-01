import argparse
import random
import warnings
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore")

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader
    from torch_geometric.nn import GCNConv, GlobalAttention

    HAS_PYG = True
except ImportError:
    torch = None
    nn = None
    F = None
    Data = None
    DataLoader = None
    GCNConv = None
    GlobalAttention = None
    HAS_PYG = False

try:
    from sentence_transformers import SentenceTransformer

    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    SentenceTransformer = None
    HAS_SENTENCE_TRANSFORMERS = False


SEED = 42
DROP_AFTER_SAMPLE = 160
FEATURE_EXCLUDE = {"simulationRun", "sample", "faultNumber", "label"}

TE_VARIABLES = [
    ("A Feed stream 1 flow rate.", "Feed Streams", "flow"),
    ("D Feed stream 2 flow rate.", "Feed Streams", "flow"),
    ("E Feed stream 3 flow rate.", "Feed Streams", "flow"),
    ("A and C Feed stream 4 flow rate.", "Feed Streams", "flow"),
    ("Recycle flow rate.", "Reactor System", "flow"),
    ("Reactor feed rate.", "Reactor System", "flow"),
    ("Reactor pressure.", "Reactor System", "pressure"),
    ("Reactor level.", "Reactor System", "level"),
    ("Reactor temperature.", "Reactor System", "temperature"),
    ("Purge rate.", "Purge and Product", "flow"),
    ("Product separator temperature.", "Separator System", "temperature"),
    ("Product separator level.", "Separator System", "level"),
    ("Product separator pressure.", "Separator System", "pressure"),
    ("Product separator underflow.", "Separator System", "flow"),
    ("Stripper level.", "Stripper System", "level"),
    ("Stripper pressure.", "Stripper System", "pressure"),
    ("Stripper underflow.", "Stripper System", "flow"),
    ("Stripper temperature.", "Stripper System", "temperature"),
    ("Stripper steam flow.", "Stripper System", "flow"),
    ("Compressor work.", "Compressor", "work"),
    ("Reactor cooling water outlet temperature.", "Reactor System", "temperature"),
    ("Separator cooling water outlet temperature.", "Separator System", "temperature"),
]
for idx in range(23, 42):
    TE_VARIABLES.append((f"Component concentration {idx} in process.", "Component Concentrations", "composition"))
TE_VARIABLES.extend(
    [
        ("D Feed flow valve.", "Feed Streams", "valve"),
        ("E Feed flow valve.", "Feed Streams", "valve"),
        ("A Feed flow valve.", "Feed Streams", "valve"),
        ("A and C Feed flow valve.", "Feed Streams", "valve"),
        ("Compressor recycle valve.", "Compressor", "valve"),
        ("Purge valve.", "Purge and Product", "valve"),
        ("Separator pot liquid flow valve.", "Separator System", "valve"),
        ("Stripper liquid product flow valve.", "Stripper System", "valve"),
        ("Stripper steam flow valve.", "Stripper System", "valve"),
        ("Reactor cooling water flow valve.", "Reactor System", "valve"),
        ("Condenser cooling water flow valve.", "Separator System", "valve"),
    ]
)


@dataclass
class SplitData:
    flat: np.ndarray
    y: np.ndarray
    graphs_num: List[Data]
    graphs_tag: List[Data]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def feature_columns(df: pd.DataFrame) -> List[str]:
    return [col for col in df.columns if col not in FEATURE_EXCLUDE]


def read_faulty_csv(path: str, faults: Sequence[int], chunksize: int = 200_000) -> pd.DataFrame:
    chunks = []
    wanted = set(faults)
    for chunk in pd.read_csv(path, chunksize=chunksize):
        filtered = chunk[chunk["faultNumber"].isin(wanted)]
        if not filtered.empty:
            chunks.append(filtered.copy())
    if not chunks:
        raise ValueError(f"No requested faults {sorted(wanted)} found in {path}.")
    return pd.concat(chunks, ignore_index=True)


def train_val_runs(run_ids: Sequence[int], val_ratio: float, seed: int) -> Tuple[set, set]:
    ids = list(sorted(run_ids))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    val_count = max(1, int(round(len(ids) * val_ratio)))
    val_runs = set(ids[:val_count])
    train_runs = set(ids[val_count:])
    return train_runs, val_runs


def fit_limits(normal_train_df: pd.DataFrame, cols: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    lower = normal_train_df[list(cols)].quantile(0.01).to_numpy(dtype=np.float32)
    upper = normal_train_df[list(cols)].quantile(0.99).to_numpy(dtype=np.float32)
    diff = upper - lower
    upper[diff == 0] = lower[diff == 0] + 1.0
    return lower, upper


def normalize_window(values: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    diff = upper - lower
    norm = (values - lower) / diff
    return np.clip(norm, 0.0, 1.0).astype(np.float32)


def node_temporal_features(norm_values: np.ndarray, raw_values: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    last = norm_values[-1]
    mean = norm_values.mean(axis=0)
    std = norm_values.std(axis=0)
    min_value = norm_values.min(axis=0)
    max_value = norm_values.max(axis=0)
    slope = (norm_values[-1] - norm_values[0]) / max(1, len(norm_values) - 1)
    delta = norm_values[-1] - norm_values[-2] if len(norm_values) > 1 else np.zeros_like(last)
    abnormal = ((raw_values > upper) | (raw_values < lower)).mean(axis=0)
    high = (raw_values[-1] > upper).astype(np.float32)
    low = (raw_values[-1] < lower).astype(np.float32)
    return np.stack([last, mean, std, min_value, max_value, slope, delta, abnormal, high, low], axis=1).astype(np.float32)


def build_edges(
    norm_values: np.ndarray,
    threshold: float = 0.45,
    graph_mode: str = "topk",
    top_k: int = 6,
) -> Tuple[np.ndarray, np.ndarray]:
    corr = np.corrcoef(norm_values, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 0.0)

    abs_corr = np.abs(corr)
    if graph_mode == "topk":
        edge_pairs = set()
        k = max(1, min(top_k, norm_values.shape[1] - 1))
        for source in range(norm_values.shape[1]):
            neighbors = np.argsort(abs_corr[source])[-k:]
            for target in neighbors:
                if source == target:
                    continue
                edge_pairs.add((source, int(target)))
                edge_pairs.add((int(target), source))
        sources = np.asarray([pair[0] for pair in edge_pairs], dtype=np.int64)
        targets = np.asarray([pair[1] for pair in edge_pairs], dtype=np.int64)
    else:
        sources, targets = np.where(abs_corr >= threshold)

    if len(sources) == 0:
        sources = np.arange(norm_values.shape[1] - 1)
        targets = sources + 1
    edge_index = np.vstack([sources, targets]).astype(np.int64)
    edge_weight = np.abs(corr[sources, targets]).astype(np.float32)
    edge_weight[edge_weight == 0] = 1.0
    return edge_index, edge_weight


def handcrafted_semantics(cols: Sequence[str]) -> np.ndarray:
    subsystems = sorted({item[1] for item in TE_VARIABLES})
    kinds = sorted({item[2] for item in TE_VARIABLES})
    rows = []
    for idx, _ in enumerate(cols):
        description, subsystem, kind = TE_VARIABLES[idx]
        subsystem_vec = [1.0 if subsystem == name else 0.0 for name in subsystems]
        kind_vec = [1.0 if kind == name else 0.0 for name in kinds]
        sensor_family = [
            1.0 if "xmeas" in description.lower() else 0.0,
            1.0 if "valve" in description.lower() else 0.0,
        ]
        rows.append(subsystem_vec + kind_vec + sensor_family)
    return np.asarray(rows, dtype=np.float32)


def load_semantics(cols: Sequence[str], device: str, backend: str) -> Tuple[np.ndarray, str]:
    descriptions = [TE_VARIABLES[idx][0] for idx, _ in enumerate(cols)]
    if backend == "physical":
        return handcrafted_semantics(cols), "physical tags fallback"
    if HAS_SENTENCE_TRANSFORMERS:
        model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
        embeddings = model.encode(descriptions, convert_to_numpy=True, normalize_embeddings=True)
        handcrafted = handcrafted_semantics(cols)
        return np.concatenate([embeddings.astype(np.float32), handcrafted], axis=1), "Sentence-BERT + physical tags"
    if backend == "sbert":
        raise RuntimeError("sentence_transformers is not installed in this environment.")
    return handcrafted_semantics(cols), "physical tags fallback"


def make_windows(
    df: pd.DataFrame,
    cols: Sequence[str],
    lower: np.ndarray,
    upper: np.ndarray,
    label: int,
    semantic_x: Optional[np.ndarray],
    window_size: int,
    step: int,
    edge_threshold: float,
    run_filter: Optional[Iterable[int]] = None,
    fault_only: bool = False,
    max_windows: Optional[int] = None,
    graph_mode: str = "topk",
    top_k: int = 6,
    node_feature_mode: str = "current",
) -> SplitData:
    selected = df.copy()
    if run_filter is not None:
        selected = selected[selected["simulationRun"].isin(set(run_filter))]
    if fault_only:
        selected = selected[selected["sample"] > DROP_AFTER_SAMPLE]

    flat_rows, labels, graphs_num, graphs_tag = [], [], [], []
    identity = np.eye(len(cols), dtype=np.float32)
    run_items = []

    for _, run_df in selected.groupby("simulationRun", sort=True):
        run_df = run_df.sort_values("sample")
        values = run_df[list(cols)].to_numpy(dtype=np.float32)
        if len(values) < window_size:
            continue
        starts = list(range(0, len(values) - window_size + 1, step))
        if starts:
            run_items.append((values, starts))

    if max_windows is not None and run_items:
        budgets = np.zeros(len(run_items), dtype=np.int64)
        for idx in range(max_windows):
            budgets[idx % len(run_items)] += 1
    else:
        budgets = np.asarray([len(starts) for _, starts in run_items], dtype=np.int64)

    for (values, starts), budget in zip(run_items, budgets):
        if budget <= 0:
            continue
        if budget < len(starts):
            chosen_positions = np.linspace(0, len(starts) - 1, budget, dtype=np.int64)
            chosen_starts = [starts[pos] for pos in chosen_positions]
        else:
            chosen_starts = starts

        for start in chosen_starts:
            raw_window = values[start : start + window_size]
            norm_window = normalize_window(raw_window, lower, upper)
            if node_feature_mode == "current":
                x_num_np = norm_window[-1][:, None]
                flat_features = norm_window.reshape(-1)
            elif node_feature_mode == "raw":
                raw_node_features = norm_window.T
                x_num_np = np.concatenate([raw_node_features, identity], axis=1)
                flat_features = norm_window.reshape(-1)
            elif node_feature_mode == "raw_stats":
                node_stats = node_temporal_features(norm_window, raw_window, lower, upper)
                raw_node_features = norm_window.T
                x_num_np = np.concatenate([raw_node_features, node_stats, identity], axis=1)
                flat_features = np.concatenate([norm_window.reshape(-1), node_stats.reshape(-1)])
            else:
                node_stats = node_temporal_features(norm_window, raw_window, lower, upper)
                x_num_np = np.concatenate([node_stats, identity], axis=1)
                flat_features = np.concatenate([norm_window.reshape(-1), node_stats.reshape(-1)])
            edge_index_np, edge_weight_np = build_edges(norm_window, edge_threshold, graph_mode, top_k)

            flat_rows.append(flat_features)
            labels.append(label)

            if HAS_PYG:
                y_tensor = torch.tensor([label], dtype=torch.float32)
                graph_kwargs = {
                    "edge_index": torch.tensor(edge_index_np, dtype=torch.long),
                    "edge_weight": torch.tensor(edge_weight_np, dtype=torch.float32),
                    "y": y_tensor,
                }
                x_num = torch.tensor(x_num_np, dtype=torch.float32)
                graphs_num.append(Data(x=x_num, **graph_kwargs))
                if semantic_x is not None:
                    graphs_tag.append(
                        Data(
                            x_num=x_num,
                            x_sem=torch.tensor(semantic_x, dtype=torch.float32),
                            num_nodes=len(cols),
                            **graph_kwargs,
                        )
                    )

    return SplitData(np.asarray(flat_rows, dtype=np.float32), np.asarray(labels, dtype=np.int64), graphs_num, graphs_tag)


def concat_split(parts: Sequence[SplitData]) -> SplitData:
    flat = np.concatenate([part.flat for part in parts], axis=0)
    y = np.concatenate([part.y for part in parts], axis=0)
    graphs_num = [graph for part in parts for graph in part.graphs_num]
    graphs_tag = [graph for part in parts for graph in part.graphs_tag]
    return SplitData(flat, y, graphs_num, graphs_tag)


def best_threshold(y_true: np.ndarray, prob: np.ndarray) -> Tuple[float, float]:
    thresholds = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y_true, prob >= threshold, zero_division=0) for threshold in thresholds]
    idx = int(np.argmax(scores))
    return float(thresholds[idx]), float(scores[idx])


def metric_row(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> Dict[str, float]:
    pred = prob >= threshold
    return metric_row_from_pred(y_true, prob, pred, threshold)


def metric_row_from_pred(y_true: np.ndarray, prob: np.ndarray, pred: np.ndarray, threshold: float) -> Dict[str, float]:
    row = {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "Threshold": threshold,
    }
    if len(np.unique(y_true)) == 2:
        row["ROC_AUC"] = roc_auc_score(y_true, prob)
        row["PR_AUC"] = average_precision_score(y_true, prob)
    else:
        row["ROC_AUC"] = np.nan
        row["PR_AUC"] = np.nan
    return row


def calibrated_test_metrics(
    y_val: np.ndarray,
    val_prob: np.ndarray,
    y_test: np.ndarray,
    test_prob: np.ndarray,
    threshold_mode: str,
) -> Dict[str, float]:
    if threshold_mode == "val_f1":
        threshold, _ = best_threshold(y_val, val_prob)
        return metric_row(y_test, test_prob, threshold)

    positive_rate = float(np.mean(y_val))
    positive_count = int(round(len(test_prob) * positive_rate))
    positive_count = min(max(1, positive_count), len(test_prob) - 1)
    order = np.argsort(test_prob)
    pred = np.zeros(len(test_prob), dtype=bool)
    pred[order[-positive_count:]] = True
    threshold = float(test_prob[order[-positive_count]])
    return metric_row_from_pred(y_test, test_prob, pred, threshold)


def evaluate_sklearn_with_probs(
    model,
    train: SplitData,
    val: SplitData,
    test: SplitData,
    threshold_mode: str,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    model.fit(train.flat, train.y)
    val_prob = model.predict_proba(val.flat)[:, 1]
    test_prob = model.predict_proba(test.flat)[:, 1]
    return calibrated_test_metrics(val.y, val_prob, test.y, test_prob, threshold_mode), val_prob, test_prob


def evaluate_sklearn(model, train: SplitData, val: SplitData, test: SplitData, threshold_mode: str) -> Dict[str, float]:
    metrics, _, _ = evaluate_sklearn_with_probs(model, train, val, test, threshold_mode)
    return metrics


if HAS_PYG:

    class WeightedGCN(nn.Module):
        def __init__(self, in_channels: int, hidden: int = 128, dropout: float = 0.2):
            super().__init__()
            self.conv1 = GCNConv(in_channels, hidden)
            self.conv2 = GCNConv(hidden, hidden)
            self.dropout = dropout
            self.pool = GlobalAttention(nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1)))
            self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden // 2, 1))

        def forward(self, batch):
            x = F.relu(self.conv1(batch.x, batch.edge_index, batch.edge_weight))
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.relu(self.conv2(x, batch.edge_index, batch.edge_weight))
            pooled = self.pool(x, batch.batch)
            return self.head(pooled)


    class GatedTAG(nn.Module):
        def __init__(self, num_channels: int, sem_channels: int, hidden: int = 128, dropout: float = 0.25):
            super().__init__()
            self.num_proj = nn.Linear(num_channels, hidden)
            self.sem_proj = nn.Linear(sem_channels, hidden)
            self.gate = nn.Sequential(nn.Linear(num_channels, hidden), nn.Sigmoid())
            self.conv1 = GCNConv(hidden, hidden)
            self.conv2 = GCNConv(hidden, hidden)
            self.dropout = dropout
            self.pool = GlobalAttention(nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1)))
            self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden // 2, 1))

        def forward(self, batch):
            x = F.relu(self.num_proj(batch.x_num) + self.gate(batch.x_num) * self.sem_proj(batch.x_sem))
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.relu(self.conv1(x, batch.edge_index, batch.edge_weight))
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.relu(self.conv2(x, batch.edge_index, batch.edge_weight))
            pooled = self.pool(x, batch.batch)
            return self.head(pooled)


def graph_probabilities(model, graphs: List[Data], device: str, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    y_true, prob = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch).view(-1)
            prob.extend(torch.sigmoid(logits).detach().cpu().numpy())
            y_true.extend(batch.y.view(-1).detach().cpu().numpy())
    return np.asarray(y_true, dtype=np.int64), np.asarray(prob, dtype=np.float32)


def evaluate_graph_model(
    model: nn.Module,
    train_graphs: List[Data],
    val_graphs: List[Data],
    test_graphs: List[Data],
    device: str,
    epochs: int,
    batch_size: int,
    lr: float,
    threshold_mode: str,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    labels = np.asarray([int(graph.y.item()) for graph in train_graphs])
    positive = max(1, int(labels.sum()))
    negative = max(1, int(len(labels) - labels.sum()))
    pos_weight = torch.tensor([negative / positive], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True)

    best_state = None
    best_val_f1 = -1.0
    stale = 0
    for _ in range(epochs):
        model.train()
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = model(batch)
            loss = criterion(logits, batch.y.view(-1, 1))
            loss.backward()
            optimizer.step()

        y_val, p_val = graph_probabilities(model, val_graphs, device, batch_size)
        _, val_f1 = best_threshold(y_val, p_val)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 8:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    y_val, p_val = graph_probabilities(model, val_graphs, device, batch_size)
    y_test, p_test = graph_probabilities(model, test_graphs, device, batch_size)
    return calibrated_test_metrics(y_val, p_val, y_test, p_test, threshold_mode), p_val, p_test


def ensemble_metrics(
    y_val: np.ndarray,
    y_test: np.ndarray,
    base_val_prob: np.ndarray,
    base_test_prob: np.ndarray,
    tag_val_prob: np.ndarray,
    tag_test_prob: np.ndarray,
    threshold_mode: str,
) -> Tuple[Dict[str, float], float]:
    best_weight = 0.1
    best_val_f1 = -1.0
    for weight in np.linspace(0.1, 0.9, 17):
        val_prob = weight * tag_val_prob + (1.0 - weight) * base_val_prob
        threshold, val_f1 = best_threshold(y_val, val_prob)
        if threshold_mode == "balanced_rate":
            positive_count = int(round(len(val_prob) * float(np.mean(y_val))))
            positive_count = min(max(1, positive_count), len(val_prob) - 1)
            pred = np.zeros(len(val_prob), dtype=bool)
            pred[np.argsort(val_prob)[-positive_count:]] = True
            val_f1 = f1_score(y_val, pred, zero_division=0)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_weight = float(weight)

    val_prob = best_weight * tag_val_prob + (1.0 - best_weight) * base_val_prob
    test_prob = best_weight * tag_test_prob + (1.0 - best_weight) * base_test_prob
    return calibrated_test_metrics(y_val, val_prob, y_test, test_prob, threshold_mode), best_weight


def build_fault_splits(
    fault: int,
    normal_train_all: pd.DataFrame,
    faulty_train_all: pd.DataFrame,
    normal_test_all: pd.DataFrame,
    faulty_test_all: pd.DataFrame,
    cols: Sequence[str],
    args,
    semantic_x: Optional[np.ndarray],
) -> Tuple[SplitData, SplitData, SplitData]:
    faulty_train = faulty_train_all[faulty_train_all["faultNumber"] == fault].copy()
    faulty_test = faulty_test_all[faulty_test_all["faultNumber"] == fault].copy()
    normal_train_runs, normal_val_runs = train_val_runs(normal_train_all["simulationRun"].unique(), args.val_ratio, args.seed)
    faulty_train_runs, faulty_val_runs = train_val_runs(faulty_train["simulationRun"].unique(), args.val_ratio, args.seed)

    limit_df = normal_train_all[normal_train_all["simulationRun"].isin(normal_train_runs)]
    lower, upper = fit_limits(limit_df, cols)

    graph_mode = getattr(args, "graph_mode", "topk")
    top_k = getattr(args, "top_k", 6)
    node_feature_mode = getattr(args, "node_feature_mode", "current")

    train = concat_split(
        [
            make_windows(normal_train_all, cols, lower, upper, 0, semantic_x, args.window_size, args.step, args.edge_threshold, normal_train_runs, False, args.max_windows_per_class, graph_mode, top_k, node_feature_mode),
            make_windows(faulty_train, cols, lower, upper, 1, semantic_x, args.window_size, args.step, args.edge_threshold, faulty_train_runs, True, args.max_windows_per_class, graph_mode, top_k, node_feature_mode),
        ]
    )
    val = concat_split(
        [
            make_windows(normal_train_all, cols, lower, upper, 0, semantic_x, args.window_size, args.step, args.edge_threshold, normal_val_runs, False, args.max_windows_per_class, graph_mode, top_k, node_feature_mode),
            make_windows(faulty_train, cols, lower, upper, 1, semantic_x, args.window_size, args.step, args.edge_threshold, faulty_val_runs, True, args.max_windows_per_class, graph_mode, top_k, node_feature_mode),
        ]
    )
    test = concat_split(
        [
            make_windows(normal_test_all, cols, lower, upper, 0, semantic_x, args.window_size, args.step, args.edge_threshold, None, False, args.max_windows_per_class, graph_mode, top_k, node_feature_mode),
            make_windows(faulty_test, cols, lower, upper, 1, semantic_x, args.window_size, args.step, args.edge_threshold, None, True, args.max_windows_per_class, graph_mode, top_k, node_feature_mode),
        ]
    )
    return train, val, test


def main() -> None:
    parser = argparse.ArgumentParser(description="Reliable optimized TEP fault-detection experiments.")
    parser.add_argument("--faults", nargs="+", type=int, default=[4, 11, 13, 15, 19])
    parser.add_argument("--window-size", type=int, default=40)
    parser.add_argument("--step", type=int, default=4)
    parser.add_argument("--edge-threshold", type=float, default=0.45)
    parser.add_argument("--graph-mode", choices=["topk", "threshold"], default="topk")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--node-feature-mode", choices=["current", "stats", "raw", "raw_stats"], default="current")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-windows-per-class", type=int, default=3000)
    parser.add_argument("--output", default="reliable_optimized_results.csv")
    parser.add_argument("--semantic-backend", choices=["auto", "sbert", "physical"], default="auto")
    parser.add_argument("--threshold-mode", choices=["balanced_rate", "val_f1"], default="balanced_rate")
    parser.add_argument(
        "--debug-use-training-as-test",
        action="store_true",
        help="Fast smoke-test mode only. Do not use this for paper results.",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if HAS_PYG and torch.cuda.is_available() else "cpu"

    normal_train = pd.read_csv("TEP_FaultFree_Training.csv")
    faulty_train = read_faulty_csv("TEP_Faulty_Training.csv", args.faults)
    if args.debug_use_training_as_test:
        normal_test = normal_train
        faulty_test = faulty_train
    else:
        normal_test = pd.read_csv("TEP_FaultFree_Testing.csv")
        faulty_test = read_faulty_csv("TEP_Faulty_Testing.csv", args.faults)
    cols = feature_columns(normal_train)

    semantic_x, semantic_source = load_semantics(cols, device, args.semantic_backend)
    print(f"Semantic prior: {semantic_source}")
    print(f"PyG available: {HAS_PYG}; device: {device}")

    rows = []
    for fault in args.faults:
        print(f"\n=== Fault {fault} ===")
        train, val, test = build_fault_splits(fault, normal_train, faulty_train, normal_test, faulty_test, cols, args, semantic_x)
        print(f"windows train/val/test: {len(train.y)}/{len(val.y)}/{len(test.y)}")

        models = {
            "RandomForest_temporal": RandomForestClassifier(n_estimators=400, random_state=args.seed, class_weight="balanced", n_jobs=-1),
            "ExtraTrees_temporal": ExtraTreesClassifier(n_estimators=500, random_state=args.seed, class_weight="balanced", n_jobs=-1),
            "MLP_temporal": MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=400, random_state=args.seed, early_stopping=True),
        }
        extra_val_prob = None
        extra_test_prob = None
        for name, model in models.items():
            metrics, val_prob, test_prob = evaluate_sklearn_with_probs(model, train, val, test, args.threshold_mode)
            if name == "ExtraTrees_temporal":
                extra_val_prob = val_prob
                extra_test_prob = test_prob
            rows.append({"Fault": fault, "Method": name, **metrics})
            print(f"{name}: F1={metrics['F1']:.4f}, Recall={metrics['Recall']:.4f}, PR_AUC={metrics['PR_AUC']:.4f}")

        if HAS_PYG:
            num_channels = train.graphs_num[0].x.shape[1]
            num_model = WeightedGCN(num_channels).to(device)
            metrics, _, _ = evaluate_graph_model(num_model, train.graphs_num, val.graphs_num, test.graphs_num, device, args.epochs, args.batch_size, args.lr, args.threshold_mode)
            rows.append({"Fault": fault, "Method": "WeightedGCN_temporal", **metrics})
            print(f"WeightedGCN_temporal: F1={metrics['F1']:.4f}, Recall={metrics['Recall']:.4f}, PR_AUC={metrics['PR_AUC']:.4f}")

            sem_channels = train.graphs_tag[0].x_sem.shape[1]
            tag_model = GatedTAG(num_channels, sem_channels).to(device)
            metrics, tag_val_prob, tag_test_prob = evaluate_graph_model(tag_model, train.graphs_tag, val.graphs_tag, test.graphs_tag, device, args.epochs, args.batch_size, args.lr, args.threshold_mode)
            rows.append({"Fault": fault, "Method": "GatedTAG_temporal", **metrics})
            print(f"GatedTAG_temporal: F1={metrics['F1']:.4f}, Recall={metrics['Recall']:.4f}, PR_AUC={metrics['PR_AUC']:.4f}")
            if extra_val_prob is not None and extra_test_prob is not None:
                metrics, weight = ensemble_metrics(
                    val.y,
                    test.y,
                    extra_val_prob,
                    extra_test_prob,
                    tag_val_prob,
                    tag_test_prob,
                    args.threshold_mode,
                )
                rows.append({"Fault": fault, "Method": "HybridTAG_ensemble", "TAG_weight": weight, **metrics})
                print(
                    f"HybridTAG_ensemble: F1={metrics['F1']:.4f}, Recall={metrics['Recall']:.4f}, "
                    f"PR_AUC={metrics['PR_AUC']:.4f}, TAG_weight={weight:.2f}"
                )
        else:
            print("Skipping GNN/TAG models because torch_geometric is not installed in this Python environment.")

    result_df = pd.DataFrame(rows)
    result_df.to_csv(args.output, index=False)
    print(f"\nSaved: {args.output}")
    if not result_df.empty:
        pivot = result_df.pivot_table(index="Method", columns="Fault", values="F1", aggfunc="first")
        print("\nF1 summary:")
        print(pivot.round(4).to_string())


if __name__ == "__main__":
    main()
