import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.neural_network import MLPClassifier

from te_reliable_optimized import (
    HAS_PYG,
    GatedTAG,
    SplitData,
    WeightedGCN,
    concat_split,
    feature_columns,
    fit_limits,
    load_semantics,
    make_windows,
    read_faulty_csv,
    set_seed,
    train_val_runs,
)

if HAS_PYG:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader as TorchDataLoader
    from torch.utils.data import TensorDataset
    from torch_geometric.loader import DataLoader
    from torch_geometric.nn import GCNConv, GlobalAttention
else:
    torch = None
    nn = None
    F = None
    TorchDataLoader = None
    TensorDataset = None
    DataLoader = None
    GCNConv = None
    GlobalAttention = None


FAULT_TYPES = {
    1: "A/C feed ratio step",
    2: "B composition step",
    3: "D feed temperature step",
    4: "Reactor cooling water inlet temperature step",
    5: "Condenser cooling water inlet temperature step",
    6: "A feed loss",
    7: "C header pressure loss",
    8: "A/B/C feed composition random variation",
    9: "D feed temperature random variation",
    10: "C feed temperature random variation",
    11: "Reactor cooling water inlet temperature random variation",
    12: "Condenser cooling water inlet temperature random variation",
    13: "Reaction kinetics slow drift",
    14: "Reactor cooling water valve sticking",
    15: "Condenser cooling water valve sticking",
    16: "Unknown fault",
    17: "Unknown fault",
    18: "Unknown fault",
    19: "Unknown fault",
    20: "Unknown fault",
}


@dataclass
class MultiClassSplits:
    train: SplitData
    val: SplitData
    test: SplitData
    class_names: List[str]
    fault_to_label: Dict[int, int]


def multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "MacroPrecision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "MacroRecall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "MacroF1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "WeightedF1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def per_class_rows(y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str], method: str) -> List[Dict[str, float]]:
    rows = []
    for label, name in enumerate(class_names):
        mask_true = y_true == label
        mask_pred = y_pred == label
        tp = int(np.sum(mask_true & mask_pred))
        fp = int(np.sum(~mask_true & mask_pred))
        fn = int(np.sum(mask_true & ~mask_pred))
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2.0 * precision * recall / max(1e-12, precision + recall)
        rows.append(
            {
                "Method": method,
                "ClassId": label,
                "ClassName": name,
                "Support": int(np.sum(mask_true)),
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
            }
        )
    return rows


def make_class_windows(
    df: pd.DataFrame,
    cols: Sequence[str],
    lower: np.ndarray,
    upper: np.ndarray,
    label: int,
    semantic_x: np.ndarray,
    args,
    run_filter=None,
    fault_only: bool = False,
) -> SplitData:
    return make_windows(
        df,
        cols,
        lower,
        upper,
        label,
        semantic_x,
        args.window_size,
        args.step,
        args.edge_threshold,
        run_filter=run_filter,
        fault_only=fault_only,
        max_windows=args.max_windows_per_class,
        graph_mode=args.graph_mode,
        top_k=args.top_k,
        node_feature_mode=args.node_feature_mode,
    )


def read_te_fault_block(path: str, fault: int) -> pd.DataFrame:
    rows_per_fault = 250_000 if "Training" in path else 480_000
    start = (fault - 1) * rows_per_fault
    columns = pd.read_csv(path, nrows=0).columns
    df = pd.read_csv(path, header=None, names=columns, skiprows=start + 1, nrows=rows_per_fault)
    if df.empty or set(df["faultNumber"].unique()) != {fault}:
        return read_faulty_csv(path, [fault])
    return df


def build_multiclass_splits(
    normal_train_all: pd.DataFrame,
    faulty_train_source,
    normal_test_all: pd.DataFrame,
    faulty_test_source,
    faults: Sequence[int],
    cols: Sequence[str],
    args,
    semantic_x: np.ndarray,
) -> MultiClassSplits:
    class_names = ["Normal"] + [f"Fault {fault}: {FAULT_TYPES.get(fault, 'Unknown')}" for fault in faults]
    fault_to_label = {fault: idx + 1 for idx, fault in enumerate(faults)}

    normal_train_runs, normal_val_runs = train_val_runs(normal_train_all["simulationRun"].unique(), args.val_ratio, args.seed)
    limit_df = normal_train_all[normal_train_all["simulationRun"].isin(normal_train_runs)]
    lower, upper = fit_limits(limit_df, cols)

    train_parts = [
        make_class_windows(normal_train_all, cols, lower, upper, 0, semantic_x, args, normal_train_runs, fault_only=False)
    ]
    val_parts = [
        make_class_windows(normal_train_all, cols, lower, upper, 0, semantic_x, args, normal_val_runs, fault_only=False)
    ]
    test_parts = [
        make_class_windows(normal_test_all, cols, lower, upper, 0, semantic_x, args, run_filter=None, fault_only=False)
    ]

    for fault in faults:
        label = fault_to_label[fault]
        if isinstance(faulty_train_source, pd.DataFrame):
            faulty_train = faulty_train_source[faulty_train_source["faultNumber"] == fault].copy()
        else:
            faulty_train = read_te_fault_block(faulty_train_source, fault)
        if isinstance(faulty_test_source, pd.DataFrame):
            faulty_test = faulty_test_source[faulty_test_source["faultNumber"] == fault].copy()
        else:
            faulty_test = read_te_fault_block(faulty_test_source, fault)
        train_runs, val_runs = train_val_runs(faulty_train["simulationRun"].unique(), args.val_ratio, args.seed)
        train_parts.append(make_class_windows(faulty_train, cols, lower, upper, label, semantic_x, args, train_runs, fault_only=True))
        val_parts.append(make_class_windows(faulty_train, cols, lower, upper, label, semantic_x, args, val_runs, fault_only=True))
        test_parts.append(make_class_windows(faulty_test, cols, lower, upper, label, semantic_x, args, run_filter=None, fault_only=True))
        del faulty_train, faulty_test

    return MultiClassSplits(
        train=concat_split(train_parts),
        val=concat_split(val_parts),
        test=concat_split(test_parts),
        class_names=class_names,
        fault_to_label=fault_to_label,
    )


def evaluate_sklearn_multiclass(model, train: SplitData, test: SplitData) -> Tuple[Dict[str, float], np.ndarray]:
    model.fit(train.flat, train.y)
    pred = model.predict(test.flat)
    return multiclass_metrics(test.y, pred), pred


def reshape_windows(split: SplitData, window_size: int, num_variables: int) -> np.ndarray:
    expected = window_size * num_variables
    if split.flat.shape[1] != expected:
        raise ValueError(
            f"Sequence baselines require flat window features with shape W*N={expected}, "
            f"but got {split.flat.shape[1]}. Use --node-feature-mode current or raw."
        )
    return split.flat.reshape(len(split.y), window_size, num_variables).astype(np.float32)


if HAS_PYG:

    class LSTMClassifier(nn.Module):
        def __init__(self, input_dim: int, num_classes: int, hidden: int = 128, num_layers: int = 2, dropout: float = 0.2):
            super().__init__()
            self.lstm = nn.LSTM(
                input_dim,
                hidden,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0.0,
                batch_first=True,
            )
            self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden // 2, num_classes))

        def forward(self, x):
            output, _ = self.lstm(x)
            return self.head(output[:, -1, :])


    class CNNLSTMClassifier(nn.Module):
        def __init__(self, input_dim: int, num_classes: int, channels: int = 128, hidden: int = 128, dropout: float = 0.2):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(input_dim, channels, kernel_size=5, padding=2),
                nn.BatchNorm1d(channels),
                nn.ReLU(),
                nn.Conv1d(channels, channels, kernel_size=3, padding=1),
                nn.BatchNorm1d(channels),
                nn.ReLU(),
            )
            self.lstm = nn.LSTM(channels, hidden, num_layers=1, batch_first=True)
            self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden // 2, num_classes))

        def forward(self, x):
            x = x.transpose(1, 2)
            x = self.conv(x).transpose(1, 2)
            output, _ = self.lstm(x)
            return self.head(output[:, -1, :])


    class TransformerClassifier(nn.Module):
        def __init__(self, input_dim: int, num_classes: int, window_size: int, hidden: int = 128, heads: int = 4, layers: int = 2, dropout: float = 0.2):
            super().__init__()
            self.input_proj = nn.Linear(input_dim, hidden)
            self.pos = nn.Parameter(torch.zeros(1, window_size, hidden))
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden,
                nhead=heads,
                dim_feedforward=hidden * 4,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
            self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden // 2, num_classes))

        def forward(self, x):
            x = self.input_proj(x) + self.pos[:, : x.shape[1], :]
            x = self.encoder(x)
            return self.head(x.mean(dim=1))


    class MultiClassWeightedGCN(nn.Module):
        def __init__(self, in_channels: int, num_classes: int, hidden: int = 128, dropout: float = 0.2):
            super().__init__()
            self.conv1 = GCNConv(in_channels, hidden)
            self.conv2 = GCNConv(hidden, hidden)
            self.dropout = dropout
            self.pool = GlobalAttention(nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1)))
            self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden // 2, num_classes))

        def forward(self, batch):
            x = F.relu(self.conv1(batch.x, batch.edge_index, batch.edge_weight))
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.relu(self.conv2(x, batch.edge_index, batch.edge_weight))
            pooled = self.pool(x, batch.batch)
            return self.head(pooled)


    class MultiClassGatedTAG(nn.Module):
        def __init__(self, num_channels: int, sem_channels: int, num_classes: int, hidden: int = 128, dropout: float = 0.25):
            super().__init__()
            self.num_proj = nn.Linear(num_channels, hidden)
            self.sem_proj = nn.Linear(sem_channels, hidden)
            self.gate = nn.Sequential(nn.Linear(num_channels, hidden), nn.Sigmoid())
            self.conv1 = GCNConv(hidden, hidden)
            self.conv2 = GCNConv(hidden, hidden)
            self.dropout = dropout
            self.pool = GlobalAttention(nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1)))
            self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden // 2, num_classes))

        def forward(self, batch):
            x = F.relu(self.num_proj(batch.x_num) + self.gate(batch.x_num) * self.sem_proj(batch.x_sem))
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.relu(self.conv1(x, batch.edge_index, batch.edge_weight))
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.relu(self.conv2(x, batch.edge_index, batch.edge_weight))
            pooled = self.pool(x, batch.batch)
            return self.head(pooled)


    class MultiClassLSTMGCN(nn.Module):
        def __init__(self, seq_len: int, num_classes: int, hidden: int = 128, lstm_hidden: int = 64, dropout: float = 0.25):
            super().__init__()
            self.seq_len = seq_len
            self.temporal = nn.LSTM(input_size=1, hidden_size=lstm_hidden, num_layers=1, batch_first=True)
            self.num_proj = nn.Linear(lstm_hidden, hidden)
            self.conv1 = GCNConv(hidden, hidden)
            self.conv2 = GCNConv(hidden, hidden)
            self.dropout = dropout
            self.pool = GlobalAttention(nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1)))
            self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden // 2, num_classes))

        def temporal_encoding(self, x_num):
            seq = x_num[:, : self.seq_len].unsqueeze(-1)
            _, (h_n, _) = self.temporal(seq)
            return h_n[-1]

        def forward(self, batch):
            z = self.temporal_encoding(batch.x)
            x = F.relu(self.num_proj(z))
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.relu(self.conv1(x, batch.edge_index, batch.edge_weight))
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.relu(self.conv2(x, batch.edge_index, batch.edge_weight))
            pooled = self.pool(x, batch.batch)
            return self.head(pooled)


    class MultiClassLSTMGatedTAG(nn.Module):
        def __init__(self, seq_len: int, sem_channels: int, num_classes: int, hidden: int = 128, lstm_hidden: int = 64, dropout: float = 0.25):
            super().__init__()
            self.seq_len = seq_len
            self.temporal = nn.LSTM(input_size=1, hidden_size=lstm_hidden, num_layers=1, batch_first=True)
            self.num_proj = nn.Linear(lstm_hidden, hidden)
            self.sem_proj = nn.Linear(sem_channels, hidden)
            self.gate = nn.Sequential(nn.Linear(lstm_hidden, hidden), nn.Sigmoid())
            self.conv1 = GCNConv(hidden, hidden)
            self.conv2 = GCNConv(hidden, hidden)
            self.dropout = dropout
            self.pool = GlobalAttention(nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1)))
            self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden // 2, num_classes))

        def temporal_encoding(self, x_num):
            seq = x_num[:, : self.seq_len].unsqueeze(-1)
            _, (h_n, _) = self.temporal(seq)
            return h_n[-1]

        def forward(self, batch):
            z = self.temporal_encoding(batch.x_num)
            x = F.relu(self.num_proj(z) + self.gate(z) * self.sem_proj(batch.x_sem))
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.relu(self.conv1(x, batch.edge_index, batch.edge_weight))
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.relu(self.conv2(x, batch.edge_index, batch.edge_weight))
            pooled = self.pool(x, batch.batch)
            return self.head(pooled)


def graph_predictions(model, graphs, device: str, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    y_true, y_pred = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            y_true.extend(batch.y.view(-1).long().detach().cpu().numpy())
            y_pred.extend(torch.argmax(logits, dim=1).detach().cpu().numpy())
    return np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64)


def class_weights(labels: np.ndarray, num_classes: int, device: str):
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def sequence_predictions(model, x: np.ndarray, y: np.ndarray, device: str, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
    dataset = TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
    loader = TorchDataLoader(dataset, batch_size=batch_size, shuffle=False)
    y_true, y_pred = [], []
    model.eval()
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            y_true.extend(yb.numpy())
            y_pred.extend(torch.argmax(logits, dim=1).detach().cpu().numpy())
    return np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64)


def evaluate_sequence_multiclass(model, train: SplitData, val: SplitData, test: SplitData, num_classes: int, num_variables: int, device: str, args) -> Tuple[Dict[str, float], np.ndarray]:
    x_train = reshape_windows(train, args.window_size, num_variables)
    x_val = reshape_windows(val, args.window_size, num_variables)
    x_test = reshape_windows(test, args.window_size, num_variables)

    criterion = nn.CrossEntropyLoss(weight=class_weights(train.y, num_classes, device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    dataset = TensorDataset(torch.tensor(x_train, dtype=torch.float32), torch.tensor(train.y, dtype=torch.long))
    loader = TorchDataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    best_state = None
    best_val_macro_f1 = -1.0
    stale = 0
    for _ in range(args.epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        y_val, pred_val = sequence_predictions(model, x_val, val.y, device, args.batch_size)
        val_macro_f1 = f1_score(y_val, pred_val, average="macro", zero_division=0)
        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    y_test, pred_test = sequence_predictions(model, x_test, test.y, device, args.batch_size)
    return multiclass_metrics(y_test, pred_test), pred_test


def evaluate_graph_multiclass(model, train_graphs, val_graphs, test_graphs, num_classes: int, device: str, args) -> Tuple[Dict[str, float], np.ndarray]:
    labels = np.asarray([int(graph.y.item()) for graph in train_graphs], dtype=np.int64)
    criterion = nn.CrossEntropyLoss(weight=class_weights(labels, num_classes, device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loader = DataLoader(train_graphs, batch_size=args.batch_size, shuffle=True)

    best_state = None
    best_val_macro_f1 = -1.0
    stale = 0
    for _ in range(args.epochs):
        model.train()
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = model(batch)
            loss = criterion(logits, batch.y.view(-1).long())
            loss.backward()
            optimizer.step()

        y_val, pred_val = graph_predictions(model, val_graphs, device, args.batch_size)
        val_macro_f1 = f1_score(y_val, pred_val, average="macro", zero_division=0)
        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    y_test, pred_test = graph_predictions(model, test_graphs, device, args.batch_size)
    return multiclass_metrics(y_test, pred_test), pred_test


def save_outputs(rows, per_class, confusion_rows, args) -> None:
    for path in [args.output, args.per_class_output, args.confusion_output]:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    pd.DataFrame(per_class).to_csv(args.per_class_output, index=False)
    pd.DataFrame(confusion_rows).to_csv(args.confusion_output, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="21-class TE fault diagnosis with process-aware text-attributed dynamic graphs.")
    parser.add_argument("--faults", nargs="+", type=int, default=list(range(1, 21)))
    parser.add_argument("--window-size", type=int, default=40)
    parser.add_argument("--step", type=int, default=4)
    parser.add_argument("--edge-threshold", type=float, default=0.45)
    parser.add_argument("--graph-mode", choices=["topk", "threshold"], default="topk")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--node-feature-mode", choices=["current", "stats", "raw", "raw_stats"], default="raw")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-windows-per-class", type=int, default=1500)
    parser.add_argument("--semantic-backend", choices=["auto", "sbert", "physical"], default="physical")
    parser.add_argument("--include-rf", action="store_true")
    parser.add_argument("--include-mlp", action="store_true")
    parser.add_argument("--include-lstm", action="store_true")
    parser.add_argument("--include-cnn-lstm", action="store_true")
    parser.add_argument("--include-transformer", action="store_true")
    parser.add_argument("--include-gcn", action="store_true")
    parser.add_argument("--include-tag", action="store_true")
    parser.add_argument("--include-lstm-gcn", action="store_true")
    parser.add_argument("--include-lstm-tag", action="store_true")
    parser.add_argument("--skip-extra-trees", action="store_true")
    parser.add_argument("--output", default="results_multiclass_21/multiclass_21_results.csv")
    parser.add_argument("--per-class-output", default="results_multiclass_21/multiclass_21_per_class.csv")
    parser.add_argument("--confusion-output", default="results_multiclass_21/multiclass_21_confusion.csv")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if HAS_PYG and torch.cuda.is_available() else "cpu"
    print("Loading TE data...")
    normal_train = pd.read_csv("TEP_FaultFree_Training.csv")
    normal_test = pd.read_csv("TEP_FaultFree_Testing.csv")
    faulty_train = "TEP_Faulty_Training.csv"
    faulty_test = "TEP_Faulty_Testing.csv"
    cols = feature_columns(normal_train)
    semantic_x, semantic_source = load_semantics(cols, device, args.semantic_backend)
    print(f"Classes: Normal + {len(args.faults)} faults = {len(args.faults) + 1}")
    print(f"Node feature mode: {args.node_feature_mode}")
    print(f"Semantic prior: {semantic_source}")
    print(f"PyG available: {HAS_PYG}; device: {device}")

    started = time.perf_counter()
    splits = build_multiclass_splits(normal_train, faulty_train, normal_test, faulty_test, args.faults, cols, args, semantic_x)
    print(f"windows train/val/test: {len(splits.train.y)}/{len(splits.val.y)}/{len(splits.test.y)}")

    rows = []
    per_class = []
    confusion_rows = []

    models = {}
    if not args.skip_extra_trees:
        models["ExtraTrees_multiclass"] = ExtraTreesClassifier(n_estimators=500, random_state=args.seed, class_weight="balanced", n_jobs=-1)
    if args.include_rf:
        models["RandomForest_multiclass"] = RandomForestClassifier(n_estimators=400, random_state=args.seed, class_weight="balanced", n_jobs=-1)
    if args.include_mlp:
        models["MLP_multiclass"] = MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=400, random_state=args.seed, early_stopping=True)

    for name, model in models.items():
        metrics, pred = evaluate_sklearn_multiclass(model, splits.train, splits.test)
        rows.append({"Method": name, **metrics})
        per_class.extend(per_class_rows(splits.test.y, pred, splits.class_names, name))
        cm = confusion_matrix(splits.test.y, pred, labels=list(range(len(splits.class_names))))
        for true_idx, true_name in enumerate(splits.class_names):
            for pred_idx, pred_name in enumerate(splits.class_names):
                confusion_rows.append({"Method": name, "TrueClass": true_name, "PredClass": pred_name, "Count": int(cm[true_idx, pred_idx])})
        print(f"{name}: MacroF1={metrics['MacroF1']:.4f}, WeightedF1={metrics['WeightedF1']:.4f}, Acc={metrics['Accuracy']:.4f}")
        save_outputs(rows, per_class, confusion_rows, args)

    if HAS_PYG and (args.include_lstm or args.include_cnn_lstm or args.include_transformer):
        num_classes = len(splits.class_names)
        sequence_models = []
        if args.include_lstm:
            sequence_models.append(("LSTM_multiclass", LSTMClassifier(len(cols), num_classes).to(device)))
        if args.include_cnn_lstm:
            sequence_models.append(("CNNLSTM_multiclass", CNNLSTMClassifier(len(cols), num_classes).to(device)))
        if args.include_transformer:
            sequence_models.append(("Transformer_multiclass", TransformerClassifier(len(cols), num_classes, args.window_size).to(device)))

        for name, model in sequence_models:
            set_seed(args.seed)
            metrics, pred = evaluate_sequence_multiclass(model, splits.train, splits.val, splits.test, num_classes, len(cols), device, args)
            rows.append({"Method": name, **metrics})
            per_class.extend(per_class_rows(splits.test.y, pred, splits.class_names, name))
            cm = confusion_matrix(splits.test.y, pred, labels=list(range(num_classes)))
            for true_idx, true_name in enumerate(splits.class_names):
                for pred_idx, pred_name in enumerate(splits.class_names):
                    confusion_rows.append({"Method": name, "TrueClass": true_name, "PredClass": pred_name, "Count": int(cm[true_idx, pred_idx])})
            print(f"{name}: MacroF1={metrics['MacroF1']:.4f}, WeightedF1={metrics['WeightedF1']:.4f}, Acc={metrics['Accuracy']:.4f}")
            save_outputs(rows, per_class, confusion_rows, args)
    elif args.include_lstm or args.include_cnn_lstm or args.include_transformer:
        print("Skipping sequence models because torch is not available.")

    if HAS_PYG and (args.include_gcn or args.include_tag or args.include_lstm_gcn or args.include_lstm_tag):
        num_classes = len(splits.class_names)
        num_channels = splits.train.graphs_num[0].x.shape[1]
        if args.include_gcn:
            set_seed(args.seed)
            model = MultiClassWeightedGCN(num_channels, num_classes).to(device)
            metrics, pred = evaluate_graph_multiclass(model, splits.train.graphs_num, splits.val.graphs_num, splits.test.graphs_num, num_classes, device, args)
            rows.append({"Method": "WeightedGCN_multiclass", **metrics})
            per_class.extend(per_class_rows(splits.test.y, pred, splits.class_names, "WeightedGCN_multiclass"))
            cm = confusion_matrix(splits.test.y, pred, labels=list(range(num_classes)))
            for true_idx, true_name in enumerate(splits.class_names):
                for pred_idx, pred_name in enumerate(splits.class_names):
                    confusion_rows.append({"Method": "WeightedGCN_multiclass", "TrueClass": true_name, "PredClass": pred_name, "Count": int(cm[true_idx, pred_idx])})
            print(f"WeightedGCN_multiclass: MacroF1={metrics['MacroF1']:.4f}, WeightedF1={metrics['WeightedF1']:.4f}, Acc={metrics['Accuracy']:.4f}")
            save_outputs(rows, per_class, confusion_rows, args)

        if args.include_tag:
            set_seed(args.seed)
            sem_channels = splits.train.graphs_tag[0].x_sem.shape[1]
            model = MultiClassGatedTAG(num_channels, sem_channels, num_classes).to(device)
            metrics, pred = evaluate_graph_multiclass(model, splits.train.graphs_tag, splits.val.graphs_tag, splits.test.graphs_tag, num_classes, device, args)
            rows.append({"Method": "GatedTAG_multiclass", **metrics})
            per_class.extend(per_class_rows(splits.test.y, pred, splits.class_names, "GatedTAG_multiclass"))
            cm = confusion_matrix(splits.test.y, pred, labels=list(range(num_classes)))
            for true_idx, true_name in enumerate(splits.class_names):
                for pred_idx, pred_name in enumerate(splits.class_names):
                    confusion_rows.append({"Method": "GatedTAG_multiclass", "TrueClass": true_name, "PredClass": pred_name, "Count": int(cm[true_idx, pred_idx])})
            print(f"GatedTAG_multiclass: MacroF1={metrics['MacroF1']:.4f}, WeightedF1={metrics['WeightedF1']:.4f}, Acc={metrics['Accuracy']:.4f}")
            save_outputs(rows, per_class, confusion_rows, args)

        if args.include_lstm_gcn:
            set_seed(args.seed)
            model = MultiClassLSTMGCN(args.window_size, num_classes).to(device)
            metrics, pred = evaluate_graph_multiclass(model, splits.train.graphs_num, splits.val.graphs_num, splits.test.graphs_num, num_classes, device, args)
            rows.append({"Method": "LSTMGCN_multiclass", **metrics})
            per_class.extend(per_class_rows(splits.test.y, pred, splits.class_names, "LSTMGCN_multiclass"))
            cm = confusion_matrix(splits.test.y, pred, labels=list(range(num_classes)))
            for true_idx, true_name in enumerate(splits.class_names):
                for pred_idx, pred_name in enumerate(splits.class_names):
                    confusion_rows.append({"Method": "LSTMGCN_multiclass", "TrueClass": true_name, "PredClass": pred_name, "Count": int(cm[true_idx, pred_idx])})
            print(f"LSTMGCN_multiclass: MacroF1={metrics['MacroF1']:.4f}, WeightedF1={metrics['WeightedF1']:.4f}, Acc={metrics['Accuracy']:.4f}")
            save_outputs(rows, per_class, confusion_rows, args)

        if args.include_lstm_tag:
            set_seed(args.seed)
            sem_channels = splits.train.graphs_tag[0].x_sem.shape[1]
            model = MultiClassLSTMGatedTAG(args.window_size, sem_channels, num_classes).to(device)
            metrics, pred = evaluate_graph_multiclass(model, splits.train.graphs_tag, splits.val.graphs_tag, splits.test.graphs_tag, num_classes, device, args)
            rows.append({"Method": "LSTMGatedTAG_multiclass", **metrics})
            per_class.extend(per_class_rows(splits.test.y, pred, splits.class_names, "LSTMGatedTAG_multiclass"))
            cm = confusion_matrix(splits.test.y, pred, labels=list(range(num_classes)))
            for true_idx, true_name in enumerate(splits.class_names):
                for pred_idx, pred_name in enumerate(splits.class_names):
                    confusion_rows.append({"Method": "LSTMGatedTAG_multiclass", "TrueClass": true_name, "PredClass": pred_name, "Count": int(cm[true_idx, pred_idx])})
            print(f"LSTMGatedTAG_multiclass: MacroF1={metrics['MacroF1']:.4f}, WeightedF1={metrics['WeightedF1']:.4f}, Acc={metrics['Accuracy']:.4f}")
            save_outputs(rows, per_class, confusion_rows, args)
    elif args.include_gcn or args.include_tag or args.include_lstm_gcn or args.include_lstm_tag:
        print("Skipping graph models because torch_geometric is not installed.")

    save_outputs(rows, per_class, confusion_rows, args)
    print(f"\nSaved: {args.output}")
    print(f"Saved: {args.per_class_output}")
    print(f"Saved: {args.confusion_output}")
    print(f"Total runtime: {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
