import importlib.util
import os
import sys

os.environ["OMP_NUM_THREADS"] = "2"
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import argparse

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

parser = argparse.ArgumentParser()
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
ROOT = args.source.resolve()
W = args.output.resolve()
A = W / "analysis"
F = A / "figures"
F.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))
sp = importlib.util.spec_from_file_location(
    "original_plots", ROOT / "aggregate_plots.py"
)
mod = importlib.util.module_from_spec(sp)
sp.loader.exec_module(mod)
B = pd.read_csv(A / "bootstrap_long.csv")
C = pd.read_csv(A / "comparisons.csv")
names = mod._dataset_name_map()
cols = {
    "AUC": "AUC_PoM",
    "AP": "PR_AUC_PoM",
    "LogLoss": "LogLoss_PoM",
    "Brier": "Brier_PoM",
}


def samples(dirs, include_wrong_sign=False):
    frames = []
    for ds in dirs:
        for lib in ["XGBoost", "LightGBM", "CatBoost"]:
            for reg in ["Constrained"] + (
                ["Wrong-sign"] if include_wrong_sign and lib == "XGBoost" else []
            ):
                part = B[(B.dataset == ds) & (B.library == lib) & (B.regime == reg)]
                frame = pd.DataFrame(
                    {
                        v: part.loc[part.metric == k, "pom"].to_numpy()
                        for k, v in cols.items()
                    }
                )
                frame["Dataset"] = names[ds]
                frame["Library"] = lib if reg == "Constrained" else "XGBoost Wrong-sign"
                frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def summaries(dirs, include_wrong_sign=False):
    rows = []
    for ds in dirs:
        for lib in ["XGBoost", "LightGBM", "CatBoost"]:
            for reg in ["Constrained"] + (
                ["Wrong-sign"] if include_wrong_sign and lib == "XGBoost" else []
            ):
                sub = C[(C.dataset == ds) & (C.library == lib) & (C.regime == reg)]
                row = {
                    "Dataset": names[ds],
                    "Library": lib if reg == "Constrained" else "XGBoost Wrong-sign",
                }
                for k in ["AUC", "Brier"]:
                    z = sub.loc[sub.metric == k].iloc[0]
                    row.update(
                        {
                            k + "_mean": z.pom,
                            k + "_low": z.ci_low,
                            k + "_high": z.ci_high,
                        }
                    )
                rows.append(row)
    return pd.DataFrame(rows)


mod._load_all_pom_samples = samples
mod._load_pom_results_long = summaries
mod._get_fig_path = lambda subdirs, filename: F / filename
mod.plot_aggregated_pom_violins_grid()
mod.plot_wrongsign_pom_violin_grid()
mod.plot_forest_pom_wrongsign_only()
# Same coverage plotting function, with only the Taiwan specification corrected.
local = W / "plot_results"
local.mkdir(exist_ok=True)
for ds in names:
    dest = local / ds
    dest.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / "results" / ds / "monotone_constraints_spec.csv")
    if ds == "taiwan":
        df = df[~df.Feature.isin(["X1", "X3", "X4"])]
    df.to_csv(dest / "monotone_constraints_spec.csv", index=False)
mod.RESULTS_DIR = local
mod.plot_constraints_coverage()
# Same 12 by 8 inch canvas, panel order, palette and legend as the original ICE figure.
mod.set_econ_plot_style()
fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
fig.set_constrained_layout_pads(w_pad=0.1, h_pad=0.1, wspace=0.1, hspace=0.1)
for ri, (ds, feature) in enumerate([("taiwan", "X6"), ("lending_club", "fico_n")]):
    data = joblib.load(A / f"{ds}_data.joblib")
    X = data["X_test"].copy()
    if ds == "lending_club":
        for col in ["emp_length", "purpose", "home_ownership_n", "addr_state"]:
            X[col] = X[col].astype("category")
    rng = np.random.RandomState(42)
    sample = X.iloc[rng.choice(len(X), 50, replace=False)].copy()
    grid = (
        np.sort(X[feature].dropna().unique())
        if ds == "taiwan"
        else np.linspace(X[feature].quantile(0.02), X[feature].quantile(0.98), 35)
    )
    for ci, key in enumerate(["uncon", "best"]):
        model = (
            joblib.load(A / "taiwan_xgb_best_revised.joblib")
            if ds == "taiwan" and key == "best"
            else joblib.load(ROOT / "models" / ds / f"xgb_{key}.joblib")
        )
        vals = []
        for value in grid:
            z = sample.copy()
            z[feature] = value
            vals.append(model.predict_proba(z)[:, 1])
        vals = np.asarray(vals)
        ax = axes[ri, ci]
        ax.plot(grid, vals, color=mod.PALETTE["ice"], alpha=0.13, linewidth=0.5)
        ax.plot(
            grid,
            vals.mean(axis=1),
            color=mod.PALETTE["pdp"],
            linestyle="--",
            linewidth=2,
        )
        ax.set_title("Unconstrained" if ci == 0 else "Constrained")
        ax.set_ylabel("Partial dependence")
        ax.set_xlabel(
            "X6 — Repayment status (supplied code order)"
            if ds == "taiwan"
            else "fico_n — FICO score (higher = safer)"
        )
    axes[ri, 0].text(
        0,
        1.02,
        f"({chr(97 + ri)})",
        transform=axes[ri, 0].transAxes,
        ha="left",
        va="bottom",
        fontsize=12,
        fontweight="bold",
    )
axes[0, 1].legend(
    handles=[
        Line2D(
            [0],
            [0],
            color=mod.PALETTE["ice"],
            alpha=0.5,
            linewidth=1,
            label="ICE (individual)",
        ),
        Line2D(
            [0],
            [0],
            color=mod.PALETTE["pdp"],
            linestyle="--",
            linewidth=2,
            label="Average (PDP)",
        ),
    ],
    loc="upper right",
    frameon=True,
)
fig.savefig(F / "selected_ice_pdp.png", dpi=300)
plt.close(fig)
print("Original plot layout restored; new data unchanged.")
