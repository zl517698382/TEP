import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from te_multiclass_21 import FAULT_TYPES, read_te_fault_block
from te_reliable_optimized import DROP_AFTER_SAMPLE, TE_VARIABLES, feature_columns, fit_limits, train_val_runs


def variable_metadata(cols):
    rows = []
    for idx, col in enumerate(cols):
        description, subsystem, var_type = TE_VARIABLES[idx]
        rows.append(
            {
                "Variable": col,
                "Description": description,
                "Subsystem": subsystem,
                "VariableType": var_type,
            }
        )
    return pd.DataFrame(rows)


def flat_windows(df, cols, lower, upper, label, window_size, step, max_windows, run_filter=None, fault_only=False):
    selected = df.copy()
    if run_filter is not None:
        selected = selected[selected["simulationRun"].isin(run_filter)]
    if fault_only:
        selected = selected[selected["sample"] > DROP_AFTER_SAMPLE]

    x_rows = []
    y_rows = []
    denom = np.maximum(upper - lower, 1e-6)
    for _, run_df in selected.groupby("simulationRun", sort=True):
        values = run_df.sort_values("sample")[cols].to_numpy(dtype=np.float32)
        values = np.clip((values - lower) / denom, 0.0, 1.0)
        if len(values) < window_size:
            continue
        for start in range(0, len(values) - window_size + 1, step):
            x_rows.append(values[start : start + window_size].reshape(-1))
            y_rows.append(label)
            if len(x_rows) >= max_windows:
                return np.asarray(x_rows, dtype=np.float32), np.asarray(y_rows, dtype=np.int64)
    return np.asarray(x_rows, dtype=np.float32), np.asarray(y_rows, dtype=np.int64)


def aggregate_importance(importances, window_size, num_variables):
    return importances[: window_size * num_variables].reshape(window_size, num_variables).sum(axis=0)


def plot_top(df, title, output):
    top = df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.barh(top["Variable"], top["Importance"], color="#4477AA")
    ax.set_xlabel("Aggregated feature importance")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Fast case-level ExtraTrees variable importance.")
    parser.add_argument("--faults", nargs="+", type=int, default=[4, 15])
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--step", type=int, default=4)
    parser.add_argument("--max-windows-per-class", type=int, default=1200)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results_multiclass_21/extratrees_case_variable_importance")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    normal_train = pd.read_csv("TEP_FaultFree_Training.csv")
    normal_test = pd.read_csv("TEP_FaultFree_Testing.csv")
    cols = feature_columns(normal_train)
    train_runs, _ = train_val_runs(normal_train["simulationRun"].unique(), 0.2, args.seed)
    lower, upper = fit_limits(normal_train[normal_train["simulationRun"].isin(train_runs)], cols)

    train_x_parts = []
    train_y_parts = []
    test_x_parts = []
    test_y_parts = []

    x, y = flat_windows(normal_train, cols, lower, upper, 0, args.window_size, args.step, args.max_windows_per_class, train_runs, False)
    train_x_parts.append(x)
    train_y_parts.append(y)
    x, y = flat_windows(normal_test, cols, lower, upper, 0, args.window_size, args.step, args.max_windows_per_class, None, False)
    test_x_parts.append(x)
    test_y_parts.append(y)

    for label, fault in enumerate(args.faults, start=1):
        faulty_train = read_te_fault_block("TEP_Faulty_Training.csv", fault)
        faulty_test = read_te_fault_block("TEP_Faulty_Testing.csv", fault)
        fault_train_runs, _ = train_val_runs(faulty_train["simulationRun"].unique(), 0.2, args.seed)
        x, y = flat_windows(faulty_train, cols, lower, upper, label, args.window_size, args.step, args.max_windows_per_class, fault_train_runs, True)
        train_x_parts.append(x)
        train_y_parts.append(y)
        x, y = flat_windows(faulty_test, cols, lower, upper, label, args.window_size, args.step, args.max_windows_per_class, None, True)
        test_x_parts.append(x)
        test_y_parts.append(y)

    x_train = np.vstack(train_x_parts)
    y_train = np.concatenate(train_y_parts)
    x_test = np.vstack(test_x_parts)
    y_test = np.concatenate(test_y_parts)

    order = rng.permutation(len(y_train))
    x_train = x_train[order]
    y_train = y_train[order]

    model = ExtraTreesClassifier(
        n_estimators=args.n_estimators,
        random_state=args.seed,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    print(f"Case-level ExtraTrees accuracy: {model.score(x_test, y_test):.4f}")

    meta = variable_metadata(cols)
    scores = aggregate_importance(model.feature_importances_, args.window_size, len(cols))
    df = meta.copy()
    df["Importance"] = scores
    total = df["Importance"].sum()
    df["RelativeImportance"] = df["Importance"] / total if total > 0 else 0.0
    df = df.sort_values("Importance", ascending=False).reset_index(drop=True)
    df.insert(0, "Rank", np.arange(1, len(df) + 1))
    df.to_csv(output_dir / "extratrees_case_global_variable_importance.csv", index=False)
    plot_top(df, "ExtraTrees variable contribution for selected cases", output_dir / "extratrees_case_top_variables.png")

    summary_rows = []
    for label, class_name in [(0, "Normal")] + [(i + 1, f"Fault {fault}: {FAULT_TYPES.get(fault, 'Unknown')}") for i, fault in enumerate(args.faults)]:
        mask = y_test == label
        class_acc = model.score(x_test[mask], y_test[mask]) if mask.any() else np.nan
        summary_rows.append({"Label": label, "ClassName": class_name, "Accuracy": class_acc, "Support": int(mask.sum())})
    pd.DataFrame(summary_rows).to_csv(output_dir / "extratrees_case_class_accuracy.csv", index=False)

    print(df.head(15)[["Rank", "Variable", "Description", "Subsystem", "Importance"]].to_string(index=False))
    print(f"Saved outputs to {output_dir}")
    print("Note: feature importance is an auxiliary attribution reference, not root-cause proof.")


if __name__ == "__main__":
    main()
