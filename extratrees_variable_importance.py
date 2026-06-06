import argparse
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.inspection import permutation_importance

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from te_multiclass_21 import FAULT_TYPES, build_multiclass_splits
from te_reliable_optimized import TE_VARIABLES, feature_columns, load_semantics, set_seed


def variable_metadata(cols):
    rows = []
    for idx, col in enumerate(cols):
        description, subsystem, var_type = TE_VARIABLES[idx]
        rows.append(
            {
                "VariableIndex": idx,
                "Variable": col,
                "Description": description,
                "Subsystem": subsystem,
                "VariableType": var_type,
            }
        )
    return pd.DataFrame(rows)


def aggregate_importance(importances: np.ndarray, window_size: int, num_variables: int) -> np.ndarray:
    expected = window_size * num_variables
    if importances.shape[0] < expected:
        raise ValueError(f"Expected at least {expected} importances, got {importances.shape[0]}")
    return importances[:expected].reshape(window_size, num_variables).sum(axis=0)


def plot_top_variables(df: pd.DataFrame, title: str, output: Path, value_col: str) -> None:
    top = df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.barh(top["Variable"], top[value_col], color="#4477AA")
    ax.set_xlabel(value_col)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate ExtraTrees feature importance to TE process variables.")
    parser.add_argument("--faults", nargs="+", type=int, default=[4, 15])
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--step", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--max-windows-per-class", type=int, default=3000)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--semantic-backend", choices=["auto", "sbert", "physical"], default="physical")
    parser.add_argument("--output-dir", default="results_multiclass_21/extratrees_variable_importance")
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--permutation-samples", type=int, default=1200)
    parser.add_argument("--permutation-repeats", type=int, default=3)
    parser.add_argument("--skip-permutation", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    normal_train = pd.read_csv("TEP_FaultFree_Training.csv")
    normal_test = pd.read_csv("TEP_FaultFree_Testing.csv")
    cols = feature_columns(normal_train)
    semantic_x, _ = load_semantics(cols, "cpu", args.semantic_backend)

    split_args = SimpleNamespace(
        faults=list(range(1, 21)),
        window_size=args.window_size,
        step=args.step,
        edge_threshold=0.45,
        graph_mode="topk",
        top_k=args.top_k,
        node_feature_mode="raw",
        max_windows_per_class=args.max_windows_per_class,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    splits = build_multiclass_splits(
        normal_train,
        "TEP_Faulty_Training.csv",
        normal_test,
        "TEP_Faulty_Testing.csv",
        list(range(1, 21)),
        cols,
        split_args,
        semantic_x,
    )

    model = ExtraTreesClassifier(
        n_estimators=args.n_estimators,
        random_state=args.seed,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(splits.train.flat, splits.train.y)

    meta = variable_metadata(cols)
    variable_scores = aggregate_importance(model.feature_importances_, args.window_size, len(cols))
    global_df = meta.copy()
    global_df["Importance"] = variable_scores
    total = global_df["Importance"].sum()
    if total > 0:
        global_df["RelativeImportance"] = global_df["Importance"] / total
    else:
        global_df["RelativeImportance"] = 0.0
    global_df = global_df.sort_values("Importance", ascending=False).reset_index(drop=True)
    global_df.insert(0, "Rank", np.arange(1, len(global_df) + 1))
    global_df.to_csv(output_dir / "extratrees_global_variable_importance.csv", index=False)
    plot_top_variables(global_df, "ExtraTrees global variable importance", output_dir / "extratrees_global_top_variables.png", "Importance")

    if not args.skip_permutation:
        rng = np.random.default_rng(args.seed)
        selected_indices = []
        for label in [0] + args.faults:
            candidates = np.where(splits.test.y == label)[0]
            if len(candidates) == 0:
                continue
            per_class_n = max(1, args.permutation_samples // (len(args.faults) + 1))
            selected_indices.extend(rng.choice(candidates, size=min(per_class_n, len(candidates)), replace=False).tolist())
        selected_indices = np.asarray(selected_indices, dtype=int)
        perm = permutation_importance(
            model,
            splits.test.flat[selected_indices],
            splits.test.y[selected_indices],
            n_repeats=args.permutation_repeats,
            random_state=args.seed,
            n_jobs=-1,
            scoring="f1_macro",
        )
        perm_scores = aggregate_importance(perm.importances_mean, args.window_size, len(cols))
        perm_df = meta.copy()
        perm_df["PermutationImportance"] = perm_scores
        perm_df = perm_df.sort_values("PermutationImportance", ascending=False).reset_index(drop=True)
        perm_df.insert(0, "Rank", np.arange(1, len(perm_df) + 1))
        perm_df.to_csv(output_dir / "extratrees_permutation_variable_importance.csv", index=False)
        plot_top_variables(
            perm_df,
            "ExtraTrees permutation variable importance",
            output_dir / "extratrees_permutation_top_variables.png",
            "PermutationImportance",
        )

    print("Top global variables:")
    print(global_df.head(15)[["Rank", "Variable", "Description", "Subsystem", "Importance"]].to_string(index=False))
    print(f"Saved outputs to {output_dir}")
    print("Note: feature importance is an auxiliary model-attribution reference, not deterministic root-cause evidence.")


if __name__ == "__main__":
    main()
