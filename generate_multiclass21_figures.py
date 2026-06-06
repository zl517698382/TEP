import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from te_reliable_optimized import DROP_AFTER_SAMPLE, TE_VARIABLES, feature_columns, read_faulty_csv


def save_per_class_plot(per_class_path: Path, out_path: Path, method: str) -> None:
    df = pd.read_csv(per_class_path)
    df = df[df["Method"] == method].copy()
    if df.empty:
        raise ValueError(f"No rows found for method {method} in {per_class_path}")
    df["Label"] = df["ClassId"].astype(str)

    fig, ax = plt.subplots(figsize=(11, 4.8))
    colors = ["#4477AA" if value >= 0.7 else "#CC6677" for value in df["F1"]]
    ax.bar(df["Label"], df["F1"], color=colors, edgecolor="#333333", linewidth=0.3)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Class ID")
    ax.set_ylabel("F1-score")
    ax.set_title("Per-class F1 scores of LSTM-GatedTAG on the 21-class TEP task")
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    for idx in [0, 3, 9, 13, 15]:
        if idx < len(df):
            ax.text(idx, min(1.03, df.iloc[idx]["F1"] + 0.035), f"{df.iloc[idx]['F1']:.2f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def save_confusion_plot(confusion_path: Path, out_path: Path, method: str) -> None:
    df = pd.read_csv(confusion_path)
    df = df[df["Method"] == method].copy()
    if df.empty:
        raise ValueError(f"No rows found for method {method} in {confusion_path}")

    true_classes = list(dict.fromkeys(df["TrueClass"]))
    pred_classes = list(dict.fromkeys(df["PredClass"]))
    matrix = (
        df.pivot(index="TrueClass", columns="PredClass", values="Count")
        .reindex(index=true_classes, columns=pred_classes)
        .fillna(0)
        .to_numpy(dtype=float)
    )
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    im = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Normalized confusion matrix of LSTM-GatedTAG")
    labels = [str(i) for i in range(len(true_classes))]
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.tick_params(axis="x", rotation=90)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Normalized count")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def corr_matrices(df: pd.DataFrame, cols, window_size: int, step: int, max_windows: int, fault_only: bool) -> np.ndarray:
    selected = df[df["sample"] > DROP_AFTER_SAMPLE].copy() if fault_only else df.copy()
    matrices = []
    for _, run_df in selected.groupby("simulationRun", sort=True):
        values = run_df.sort_values("sample")[cols].to_numpy(dtype=np.float32)
        if len(values) < window_size:
            continue
        for start in range(0, len(values) - window_size + 1, step):
            window = values[start : start + window_size]
            corr = np.corrcoef(window, rowvar=False)
            corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
            corr = np.abs(corr)
            np.fill_diagonal(corr, 0.0)
            matrices.append(corr.astype(np.float32))
            if len(matrices) >= max_windows:
                return np.stack(matrices)
    if not matrices:
        raise ValueError("No valid windows were generated.")
    return np.stack(matrices)


def shattering_for_fault(normal_df, fault_df, cols, fault: int, window_size: int, step: int, max_windows: int):
    normal_adj = corr_matrices(normal_df, cols, window_size, step, max_windows, fault_only=False).mean(axis=0)
    fault_adj = corr_matrices(fault_df, cols, window_size, step, max_windows, fault_only=True).mean(axis=0)
    diff = np.abs(fault_adj - normal_adj)
    scores = diff.sum(axis=1)
    meta_rows = []
    for idx, col in enumerate(cols):
        description, subsystem, var_type = TE_VARIABLES[idx]
        meta_rows.append({"Variable": col, "Description": description, "Subsystem": subsystem, "VariableType": var_type, "Score": scores[idx]})
    var_df = pd.DataFrame(meta_rows).sort_values("Score", ascending=False)
    subsystem_df = var_df.groupby("Subsystem", as_index=False)["Score"].sum().sort_values("Score", ascending=False)
    return diff, var_df, subsystem_df


def save_shattering_plot(out_path: Path, faults, window_size: int, step: int, max_windows: int) -> None:
    normal_test = pd.read_csv("TEP_FaultFree_Testing.csv")
    faulty_test = read_faulty_csv("TEP_Faulty_Testing.csv", faults)
    cols = feature_columns(normal_test)

    fig, axes = plt.subplots(len(faults), 3, figsize=(13, 4.2 * len(faults)))
    if len(faults) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, fault in enumerate(faults):
        fault_df = faulty_test[faulty_test["faultNumber"] == fault].copy()
        diff, var_df, subsystem_df = shattering_for_fault(normal_test, fault_df, cols, fault, window_size, step, max_windows)

        ax0, ax1, ax2 = axes[row]
        im = ax0.imshow(diff, cmap="magma", aspect="auto")
        ax0.set_title(f"Fault {fault}: |A_fault - A_normal|")
        ax0.set_xlabel("Variable index")
        ax0.set_ylabel("Variable index")
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)

        top_vars = var_df.head(8).iloc[::-1]
        ax1.barh(top_vars["Variable"], top_vars["Score"], color="#228833")
        ax1.set_title(f"Fault {fault}: top variable scores")
        ax1.set_xlabel("Shattering score")
        ax1.grid(axis="x", alpha=0.25)

        top_sub = subsystem_df.head(7).iloc[::-1]
        ax2.barh(top_sub["Subsystem"], top_sub["Score"], color="#AA3377")
        ax2.set_title(f"Fault {fault}: subsystem scores")
        ax2.set_xlabel("Aggregated score")
        ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate figures for the 21-class TEP paper results.")
    parser.add_argument("--per-class", default="results_multiclass_21/formal_lstm_gatedtag_per_class.csv")
    parser.add_argument("--confusion", default="results_multiclass_21/formal_lstm_gatedtag_confusion.csv")
    parser.add_argument("--method", default="LSTMGatedTAG_multiclass")
    parser.add_argument("--out-dir", default="figures")
    parser.add_argument("--faults", nargs="+", type=int, default=[4, 13])
    parser.add_argument("--window-size", type=int, default=40)
    parser.add_argument("--step", type=int, default=4)
    parser.add_argument("--max-windows", type=int, default=3000)
    parser.add_argument("--only-shattering", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.only_shattering:
        save_per_class_plot(Path(args.per_class), out_dir / "lstmgatedtag_per_class_f1.png", args.method)
        save_confusion_plot(Path(args.confusion), out_dir / "lstmgatedtag_confusion_matrix.png", args.method)
    fault_suffix = "_".join(f"fault{fault}" for fault in args.faults)
    save_shattering_plot(out_dir / f"topological_shattering_{fault_suffix}.png", args.faults, args.window_size, args.step, args.max_windows)
    print(f"Saved figures to {out_dir}")


if __name__ == "__main__":
    main()
