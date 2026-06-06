import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from te_reliable_optimized import DROP_AFTER_SAMPLE, feature_columns, read_faulty_csv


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


def topology_change(normal_df, faulty_df, cols, window_size: int, step: int, max_windows: int) -> np.ndarray:
    normal_adj = corr_matrices(normal_df, cols, window_size, step, max_windows, fault_only=False).mean(axis=0)
    fault_adj = corr_matrices(faulty_df, cols, window_size, step, max_windows, fault_only=True).mean(axis=0)
    return np.abs(fault_adj - normal_adj)


def read_shattering_tables(results_dir: Path, fault: int):
    if fault == 15:
        variable_path = results_dir / "shattering_21_fault15_fault15_variables.csv"
        subsystem_path = results_dir / "shattering_21_fault15_fault15_subsystems.csv"
    else:
        variable_path = results_dir / f"shattering_21_fault{fault}_variables.csv"
        subsystem_path = results_dir / f"shattering_21_fault{fault}_subsystems.csv"
    return pd.read_csv(variable_path), pd.read_csv(subsystem_path)


def read_attribution_table(results_dir: Path, fault: int):
    path = results_dir / "extratrees_binary_variable_importance" / f"extratrees_fault{fault}_variable_importance.csv"
    return pd.read_csv(path)


def barh_top(ax, df, value_col, label_col, color, title, xlabel, top_n):
    top = df.head(top_n).iloc[::-1]
    ax.barh(top[label_col], top[value_col], color=color, edgecolor="#333333", linewidth=0.25)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.tick_params(axis="both", labelsize=8)
    ax.grid(axis="x", alpha=0.22, linewidth=0.6)


def main():
    parser = argparse.ArgumentParser(description="Create a combined shattering and attribution figure.")
    parser.add_argument("--faults", nargs="+", type=int, default=[4, 15])
    parser.add_argument("--window-size", type=int, default=40)
    parser.add_argument("--step", type=int, default=4)
    parser.add_argument("--max-windows", type=int, default=3000)
    parser.add_argument("--top-n", type=int, default=8)
    parser.add_argument("--results-dir", default="results_multiclass_21")
    parser.add_argument("--output", default="figures/topological_shattering_with_variable_contribution_fault4_fault15.png")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    normal_test = pd.read_csv("TEP_FaultFree_Testing.csv")
    faulty_test = read_faulty_csv("TEP_Faulty_Testing.csv", args.faults)
    cols = feature_columns(normal_test)

    fig, axes = plt.subplots(
        len(args.faults),
        4,
        figsize=(18, 4.1 * len(args.faults)),
        gridspec_kw={"width_ratios": [1.05, 1.05, 1.05, 1.05]},
    )
    if len(args.faults) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, fault in enumerate(args.faults):
        fault_df = faulty_test[faulty_test["faultNumber"] == fault].copy()
        diff = topology_change(normal_test, fault_df, cols, args.window_size, args.step, args.max_windows)
        var_df, sub_df = read_shattering_tables(results_dir, fault)
        attr_df = read_attribution_table(results_dir, fault)

        ax0, ax1, ax2, ax3 = axes[row]
        im = ax0.imshow(diff, cmap="magma", aspect="auto")
        ax0.set_title(f"Fault {fault}: topology change", fontsize=11)
        ax0.set_xlabel("Variable index", fontsize=9)
        ax0.set_ylabel("Variable index", fontsize=9)
        ax0.tick_params(axis="both", labelsize=8)
        cbar = fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
        cbar.ax.tick_params(labelsize=7)

        barh_top(
            ax1,
            var_df,
            "ShatteringScore",
            "Variable",
            "#238B45",
            f"Fault {fault}: shattering variables",
            "Shattering score",
            args.top_n,
        )
        barh_top(
            ax2,
            sub_df,
            "TotalShatteringScore",
            "Subsystem",
            "#AA3377",
            f"Fault {fault}: affected subsystems",
            "Aggregated score",
            7,
        )
        barh_top(
            ax3,
            attr_df,
            "Importance",
            "Variable",
            "#4477AA",
            f"Fault {fault}: variable contribution",
            "Feature importance",
            args.top_n,
        )

    fig.suptitle("Topology-level shattering and auxiliary variable contribution", fontsize=15, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
