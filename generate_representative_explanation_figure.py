from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results_multiclass_21"
FIGURES = ROOT / "figures"
DROP_AFTER_SAMPLE = 160
FEATURE_EXCLUDE = {"simulationRun", "sample", "faultNumber", "label"}


FAULTS = [4, 6, 15]
FAULT_LABELS = {
    4: "Fault 4: localized clear case",
    6: "Fault 6: plant-wide reconfiguration",
    15: "Fault 15: distributed boundary case",
}


def feature_columns(df):
    return [col for col in df.columns if col not in FEATURE_EXCLUDE]


def read_faulty_csv(path, faults, chunksize=200_000):
    chunks = []
    wanted = set(faults)
    for chunk in pd.read_csv(path, chunksize=chunksize):
        filtered = chunk[chunk["faultNumber"].isin(wanted)]
        if not filtered.empty:
            chunks.append(filtered.copy())
    if not chunks:
        raise ValueError(f"No requested faults {sorted(wanted)} found in {path}.")
    return pd.concat(chunks, ignore_index=True)


def corr_matrices(df, cols, window_size, step, max_windows, fault_only):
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


def topology_change(normal_df, fault_df, cols, window_size=30, step=4, max_windows=1200):
    normal_adj = corr_matrices(normal_df, cols, window_size, step, max_windows, fault_only=False).mean(axis=0)
    fault_adj = corr_matrices(fault_df, cols, window_size, step, max_windows, fault_only=True).mean(axis=0)
    return np.abs(fault_adj - normal_adj)


def importance_path(fault):
    if fault == 15:
        return RESULTS / "extratrees_quick_validation_fault15" / "extratrees_fault15_variable_importance.csv"
    return RESULTS / "extratrees_quick_validation" / f"extratrees_fault{fault}_variable_importance.csv"


def shattering_path(fault):
    return RESULTS / f"jlppi_shattering_w30_fault{fault}_variables.csv"


def barh_top(ax, df, value_col, label_col, color, title, xlabel, top_n=8):
    top = df.head(top_n).iloc[::-1]
    ax.barh(top[label_col], top[value_col], color=color, edgecolor="#333333", linewidth=0.25)
    ax.set_title(title, fontsize=10.5)
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.tick_params(axis="both", labelsize=8)
    ax.grid(axis="x", alpha=0.22, linewidth=0.6)


def short(text):
    text = str(text).rstrip(".")
    replacements = {
        "Reactor cooling water flow valve": "reactor cooling-water valve",
        "Reactor cooling water outlet temperature": "reactor cooling-water outlet temperature",
        "Reactor temperature": "reactor temperature",
        "Product separator pressure": "separator pressure",
        "Reactor pressure": "reactor pressure",
        "Compressor work": "compressor work",
        "Stripper pressure": "stripper pressure",
        "Stripper steam flow": "stripper steam flow",
        "Product separator temperature": "separator temperature",
        "Component concentration 38 in process": "component concentration 38",
        "Component concentration 33 in process": "component concentration 33",
        "Compressor recycle valve": "compressor recycle valve",
    }
    return replacements.get(text, text)


def top_list(path, n=5):
    df = pd.read_csv(path).head(n)
    return "; ".join(f"{row.Variable}: {short(row.Description)}" for row in df.itertuples(index=False))


def make_interpretation_table():
    overlap = pd.read_csv(RESULTS / "extratrees_quick_validation" / "shattering_extratrees_overlap_summary.csv")
    rows = []
    for fault in FAULTS:
        row = overlap[overlap["Fault"] == fault].iloc[0]
        rows.append(
            {
                "Fault": f"Fault {fault}",
                "Case type": FAULT_LABELS[fault].split(": ", 1)[1],
                "Top shattering variables": top_list(shattering_path(fault), 5),
                "Top ExtraTrees variables": top_list(importance_path(fault), 5),
                "Overlap@5": f"{row['Overlap@5']:.1f}",
                "Interpretation": row["Interpretation"],
            }
        )
    table = pd.DataFrame(rows)
    out_csv = RESULTS / "extratrees_quick_validation" / "representative_explanation_table.csv"
    out_md = RESULTS / "extratrees_quick_validation" / "representative_explanation_table.md"
    table.to_csv(out_csv, index=False)
    with open(out_md, "w", encoding="utf-8") as f:
        columns = list(table.columns)
        f.write("| " + " | ".join(columns) + " |\n")
        f.write("|" + "|".join(["---"] * len(columns)) + "|\n")
        for record in table.to_dict(orient="records"):
            f.write("| " + " | ".join(str(record[col]) for col in columns) + " |\n")
    return out_csv, out_md


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    normal_test = pd.read_csv(ROOT / "TEP_FaultFree_Testing.csv")
    faulty_test = read_faulty_csv(ROOT / "TEP_Faulty_Testing.csv", FAULTS)
    cols = feature_columns(normal_test)

    fig, axes = plt.subplots(
        len(FAULTS),
        3,
        figsize=(14.5, 10.8),
        gridspec_kw={"width_ratios": [1.05, 1.08, 1.08]},
    )

    for row_idx, fault in enumerate(FAULTS):
        fault_df = faulty_test[faulty_test["faultNumber"] == fault].copy()
        diff = topology_change(normal_test, fault_df, cols, max_windows=1200)
        shattering_df = pd.read_csv(shattering_path(fault))
        importance_df = pd.read_csv(importance_path(fault))

        ax0, ax1, ax2 = axes[row_idx]
        im = ax0.imshow(diff, cmap="magma", aspect="auto")
        ax0.set_title(f"{FAULT_LABELS[fault]}\nTopology change", fontsize=10.5)
        ax0.set_xlabel("Variable index", fontsize=8.5)
        ax0.set_ylabel("Variable index", fontsize=8.5)
        ax0.tick_params(axis="both", labelsize=8)
        cbar = fig.colorbar(im, ax=ax0, fraction=0.045, pad=0.025)
        cbar.ax.tick_params(labelsize=7)

        barh_top(
            ax1,
            shattering_df,
            "ShatteringScore",
            "Variable",
            "#238B45",
            f"Fault {fault}: shattering variables",
            "Shattering score",
        )
        barh_top(
            ax2,
            importance_df,
            "Importance",
            "Variable",
            "#4477AA",
            f"Fault {fault}: ExtraTrees contribution",
            "Feature importance",
        )

    fig.suptitle(
        "Representative topology-level shattering and auxiliary variable contribution",
        fontsize=14,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.972])
    png = FIGURES / "representative_shattering_extratrees_fault4_fault6_fault15.png"
    pdf = FIGURES / "representative_shattering_extratrees_fault4_fault6_fault15.pdf"
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)

    out_csv, out_md = make_interpretation_table()
    print(f"Saved figure: {png}")
    print(f"Saved figure: {pdf}")
    print(f"Saved table: {out_csv}")
    print(f"Saved table: {out_md}")


if __name__ == "__main__":
    main()
