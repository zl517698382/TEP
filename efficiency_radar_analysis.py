import argparse
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from te_reliable_optimized import HAS_PYG, handcrafted_semantics

if not HAS_PYG:
    raise RuntimeError("This script requires torch and torch_geometric.")

import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from te_multiclass_21 import (
    CNNLSTMClassifier,
    LSTMClassifier,
    MultiClassGatedTAG,
    MultiClassLSTMGCN,
    MultiClassLSTMGatedTAG,
    MultiClassWeightedGCN,
    TransformerClassifier,
)


METHOD_MAP = {
    "LSTM_multiclass": "LSTM",
    "CNNLSTM_multiclass": "CNN-LSTM",
    "Transformer_multiclass": "Transformer",
    "WeightedGCN_multiclass": "WeightedGCN",
    "GatedTAG_multiclass": "GatedTAG",
    "LSTMGCN_multiclass": "LSTM-GCN",
    "LSTMGatedTAG_multiclass": "LSTM-GatedTAG",
}


def count_parameters(model: torch.nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def make_topk_edges(num_variables: int, top_k: int):
    sources, targets = [], []
    for source in range(num_variables):
        for offset in range(1, top_k + 1):
            target = (source + offset) % num_variables
            sources.extend([source, target])
            targets.extend([target, source])
    edge_index = torch.tensor([sources, targets], dtype=torch.long)
    edge_weight = torch.ones(edge_index.shape[1], dtype=torch.float32)
    return edge_index, edge_weight


def make_graph_dataset(batch_size: int, window_size: int, num_variables: int, sem_channels: int, top_k: int, tag: bool):
    edge_index, edge_weight = make_topk_edges(num_variables, top_k)
    x_window = torch.rand(num_variables, window_size)
    identity = torch.eye(num_variables, dtype=torch.float32)
    x_num = torch.cat([x_window, identity], dim=1)
    x_sem = torch.rand(num_variables, sem_channels)
    graphs = []
    for _ in range(batch_size):
        if tag:
            graphs.append(
                Data(
                    x_num=x_num.clone(),
                    x_sem=x_sem.clone(),
                    edge_index=edge_index,
                    edge_weight=edge_weight,
                    y=torch.tensor([0], dtype=torch.long),
                    num_nodes=num_variables,
                )
            )
        else:
            graphs.append(
                Data(
                    x=x_num.clone(),
                    edge_index=edge_index,
                    edge_weight=edge_weight,
                    y=torch.tensor([0], dtype=torch.long),
                    num_nodes=num_variables,
                )
            )
    return graphs


def synchronize(device: str):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def benchmark_sequence(model, x, device: str, warmup: int, runs: int):
    model.eval()
    x = x.to(device)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        synchronize(device)
        times = []
        for _ in range(runs):
            start = time.perf_counter()
            _ = model(x)
            synchronize(device)
            times.append((time.perf_counter() - start) * 1000.0)
    return np.asarray(times, dtype=np.float64)


def benchmark_graph(model, graphs, device: str, warmup: int, runs: int):
    model.eval()
    loader = DataLoader(graphs, batch_size=len(graphs), shuffle=False)
    batch = next(iter(loader)).to(device)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(batch)
        synchronize(device)
        times = []
        for _ in range(runs):
            start = time.perf_counter()
            _ = model(batch)
            synchronize(device)
            times.append((time.perf_counter() - start) * 1000.0)
    return np.asarray(times, dtype=np.float64)


def summarize(name: str, model: torch.nn.Module, times: np.ndarray, batch_size: int, device: str):
    per_window = times / batch_size
    params = count_parameters(model)
    return {
        "Method": name,
        "Device": device,
        "BatchSize": batch_size,
        "Parameters": params,
        "ModelSizeMB": params * 4 / (1024 * 1024),
        "MeanBatchMs": times.mean(),
        "StdBatchMs": times.std(),
        "MeanMsPerWindow": per_window.mean(),
        "P95MsPerWindow": np.percentile(per_window, 95),
        "ThroughputWindowsPerSec": 1000.0 / per_window.mean(),
    }


def load_performance(path: Path):
    perf = pd.read_csv(path)
    perf = perf.copy()
    perf["Method"] = perf["Method"].replace(METHOD_MAP)
    valid = set(METHOD_MAP.values())
    perf = perf[perf["Method"].isin(valid)].copy()
    return perf[["Method", "MacroF1", "Accuracy"]]


def make_radar(summary: pd.DataFrame, output: Path):
    df = summary.copy()
    min_latency = df["MeanMsPerWindow"].min()
    min_params = df["Parameters"].min()
    max_throughput = df["ThroughputWindowsPerSec"].max()
    df["Low latency"] = min_latency / df["MeanMsPerWindow"]
    df["Compactness"] = min_params / df["Parameters"]
    df["Throughput"] = df["ThroughputWindowsPerSec"] / max_throughput

    axes = ["MacroF1", "Accuracy", "Throughput", "Low latency", "Compactness"]
    labels = ["Macro-F1", "Accuracy", "Throughput", "Low latency", "Compactness"]
    angles = np.linspace(0, 2 * np.pi, len(axes), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8.4, 8.4), subplot_kw={"polar": True})
    for _, row in df.iterrows():
        values = [float(row[axis]) for axis in axes]
        values += values[:1]
        lw = 2.4 if row["Method"] == "LSTM-GatedTAG" else 1.4
        alpha = 0.18 if row["Method"] == "LSTM-GatedTAG" else 0.06
        ax.plot(angles, values, linewidth=lw, label=row["Method"])
        ax.fill(angles, values, alpha=alpha)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title("Performance-efficiency radar comparison", fontsize=13, pad=20)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=9, frameon=False)
    fig.subplots_adjust(left=0.08, right=0.92, top=0.88, bottom=0.24)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def make_tradeoff_scatter(summary: pd.DataFrame, output: Path):
    df = summary.copy()
    colors = ["#CC6677" if method == "LSTM-GatedTAG" else "#4477AA" for method in df["Method"]]

    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    baseline = df[df["Method"] != "LSTM-GatedTAG"]
    proposed = df[df["Method"] == "LSTM-GatedTAG"]

    ax.scatter(
        baseline["MeanMsPerWindow"],
        baseline["MacroF1"],
        s=120,
        c="#4477AA",
        alpha=0.78,
        edgecolors="#222222",
        linewidths=0.7,
        label="Baselines",
    )
    if not proposed.empty:
        ax.scatter(
            proposed["MeanMsPerWindow"],
            proposed["MacroF1"],
            s=260,
            c="#CC6677",
            marker="*",
            alpha=0.95,
            edgecolors="#222222",
            linewidths=0.8,
            label="LSTM-GatedTAG",
            zorder=5,
        )

    for _, row in df.iterrows():
        x = row["MeanMsPerWindow"]
        y = row["MacroF1"]
        if row["Method"] == "LSTM-GatedTAG":
            ax.annotate(
                "LSTM-GatedTAG",
                xy=(x, y),
                xytext=(-14, 16),
                textcoords="offset points",
                fontsize=10,
                fontweight="bold",
                color="#8F1D2C",
                ha="right",
                va="bottom",
                arrowprops=dict(arrowstyle="-", color="#8F1D2C", lw=0.8, shrinkA=2, shrinkB=4),
            )
        elif row["Method"] == "LSTM-GCN":
            ax.annotate(row["Method"], xy=(x, y), xytext=(8, 8), textcoords="offset points", fontsize=9, ha="left")
        elif row["Method"] == "WeightedGCN":
            ax.annotate(row["Method"], xy=(x, y), xytext=(8, 8), textcoords="offset points", fontsize=9, ha="left")
        elif row["Method"] == "GatedTAG":
            ax.annotate(row["Method"], xy=(x, y), xytext=(8, 8), textcoords="offset points", fontsize=9, ha="left")
        elif row["Method"] == "Transformer":
            ax.annotate(row["Method"], xy=(x, y), xytext=(8, 8), textcoords="offset points", fontsize=9, ha="left")
        elif row["Method"] == "LSTM":
            ax.annotate(row["Method"], xy=(x, y), xytext=(10, 9), textcoords="offset points", fontsize=9, ha="left")
        elif row["Method"] == "CNN-LSTM":
            ax.annotate(row["Method"], xy=(x, y), xytext=(10, -8), textcoords="offset points", fontsize=9, ha="left")

    ax.set_xlabel("CPU inference latency (ms/window)", fontsize=11)
    ax.set_ylabel("Macro-F1", fontsize=11)
    ax.set_title("Performance-efficiency trade-off", fontsize=13)
    ax.grid(alpha=0.25, linewidth=0.8)
    ax.set_xlim(left=0)
    y_min = max(0.68, df["MacroF1"].min() - 0.04)
    y_max = min(0.93, df["MacroF1"].max() + 0.03)
    ax.set_ylim(y_min, y_max)

    ax.legend(loc="lower left", frameon=False, fontsize=9)
    ax.text(
        0.99,
        0.03,
        "Marker size fixed; parameter counts are reported in the efficiency table.",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Benchmark model inference efficiency and draw a radar chart.")
    parser.add_argument("--performance", default="results_multiclass_21/paper_main_results_w30.csv")
    parser.add_argument("--output-csv", default="results_multiclass_21/efficiency_inference_summary.csv")
    parser.add_argument("--radar-output", default="figures/performance_efficiency_radar.png")
    parser.add_argument("--scatter-output", default="figures/performance_efficiency_scatter.png")
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--num-variables", type=int, default=52)
    parser.add_argument("--num-classes", type=int, default=21)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    cols = [f"x{i}" for i in range(args.num_variables)]
    sem_channels = handcrafted_semantics(cols).shape[1]
    node_channels = args.window_size + args.num_variables
    x_seq = torch.rand(args.batch_size, args.window_size, args.num_variables)
    graphs_num = make_graph_dataset(args.batch_size, args.window_size, args.num_variables, sem_channels, args.top_k, tag=False)
    graphs_tag = make_graph_dataset(args.batch_size, args.window_size, args.num_variables, sem_channels, args.top_k, tag=True)

    models = [
        ("LSTM", LSTMClassifier(args.num_variables, args.num_classes), "sequence"),
        ("CNN-LSTM", CNNLSTMClassifier(args.num_variables, args.num_classes), "sequence"),
        ("Transformer", TransformerClassifier(args.num_variables, args.num_classes, args.window_size), "sequence"),
        ("WeightedGCN", MultiClassWeightedGCN(node_channels, args.num_classes), "graph_num"),
        ("GatedTAG", MultiClassGatedTAG(node_channels, sem_channels, args.num_classes), "graph_tag"),
        ("LSTM-GCN", MultiClassLSTMGCN(args.window_size, args.num_classes), "graph_num"),
        ("LSTM-GatedTAG", MultiClassLSTMGatedTAG(args.window_size, sem_channels, args.num_classes), "graph_tag"),
    ]

    rows = []
    for name, model, kind in models:
        model = model.to(device)
        if kind == "sequence":
            times = benchmark_sequence(model, x_seq, device, args.warmup, args.runs)
        elif kind == "graph_num":
            times = benchmark_graph(model, graphs_num, device, args.warmup, args.runs)
        else:
            times = benchmark_graph(model, graphs_tag, device, args.warmup, args.runs)
        rows.append(summarize(name, model, times, args.batch_size, device))

    efficiency = pd.DataFrame(rows)
    perf = load_performance(Path(args.performance))
    summary = perf.merge(efficiency, on="Method", how="inner")
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(args.radar_output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.scatter_output).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_csv, index=False)
    make_radar(summary, Path(args.radar_output))
    make_tradeoff_scatter(summary, Path(args.scatter_output))
    print(summary.to_string(index=False))
    print(f"Saved {args.output_csv}")
    print(f"Saved {args.radar_output}")
    print(f"Saved {args.scatter_output}")


if __name__ == "__main__":
    main()
