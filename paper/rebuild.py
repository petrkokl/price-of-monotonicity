"""Revision analyses. Source project is read-only; all new artifacts are task-local.
No search over test results and no new full hyperparameter tuning.
"""

import os

for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "2"
import ast
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import argparse

import matplotlib.pyplot as plt

_parser = argparse.ArgumentParser()
_parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
_parser.add_argument("--output", type=Path, default=Path("outputs"))
_args = _parser.parse_args()
ROOT = _args.source.resolve()
WORK = _args.output.resolve()
OUT = WORK / "analysis"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
DS = {
    "taiwan": "01-pk-taiwan.py",
    "polish_bankruptcy": "02-pk-polish_bankruptcy.py",
    "german_credit": "03-pk-german_credit.py",
    "give_me_some_credit": "04-pk-give_me_some_credit.py",
    "lending_club": "05-pk-lending_club.py",
}
NAMES = {
    "taiwan": "Taiwan Credit",
    "polish_bankruptcy": "Polish Bankruptcy",
    "german_credit": "German Credit",
    "give_me_some_credit": "Give Me Some Credit",
    "lending_club": "Lending Club",
}
LIBS = {"XGBoost": "xgb", "LightGBM": "lgb", "CatBoost": "cb"}
CORRECTED = {f"X{i}": 1 for i in range(6, 12)}
POLISH = {
    k: v
    for k, v in {
        "A1": -1,
        "A2": 1,
        "A3": -1,
        "A6": -1,
        "A7": -1,
        "A10": -1,
        "A22": -1,
        "A23": -1,
        "A51": 1,
    }.items()
}
GERMAN = {"Attribute2": 1, "Attribute8": 1}


def load_data(ds):
    src = ROOT / DS[ds]
    s = src.read_text()
    tree = ast.parse(s)
    end = None
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and getattr(node.value.func, "id", None) == "get_or_train_model"
        ):
            end = node.lineno - 1
            break
    assert end
    ns = {"__file__": str(src), "__name__": "revision_data"}
    old = os.getcwd()
    os.chdir(ROOT)
    try:
        exec(compile("\n".join(s.splitlines()[:end]), str(src), "exec"), ns)
    finally:
        os.chdir(old)
    return ns


def metrics(y, p):
    return dict(
        AUC=roc_auc_score(y, p),
        AP=average_precision_score(y, p),
        LogLoss=log_loss(y, p),
        Brier=brier_score_loss(y, p),
    )


def record(ds, lib, reg, y, p):
    m = metrics(y, p)
    return dict(dataset=ds, library=lib, regime=reg, **m)


def cal(y, p):
    z = logit(np.clip(p, 1e-8, 1 - 1e-8))
    y = np.asarray(y)

    def f(b):
        eta = b[0] + b[1] * z
        return np.mean(np.logaddexp(0, eta) - y * eta), np.array(
            [np.mean(expit(eta) - y), np.mean((expit(eta) - y) * z)]
        )

    fit = minimize(f, [0.0, 1.0], jac=True, method="BFGS", options={"gtol": 1e-8})
    return {
        "calibration_intercept": float(fit.x[0]),
        "calibration_slope": float(fit.x[1]),
        "converged": bool(fit.success),
        "gradient_norm": float(np.linalg.norm(fit.jac)),
    }


def fit_model(lib, base, constraints, columns):
    p = base.get_params().copy()
    if lib == "XGBoost":
        p.update(monotone_constraints=constraints, n_jobs=2)
    elif lib == "LightGBM":
        p.update(
            monotone_constraints=[constraints.get(c, 0) for c in columns],
            n_jobs=2,
            verbose=-1,
        )
    else:
        p.update(
            monotone_constraints=constraints,
            thread_count=2,
            verbose=False,
            allow_writing_files=False,
        )
    return base.__class__(**p)


def frame(ns, lib, part="test"):
    suffix = "_xgb" if lib == "XGBoost" else "_lgb" if lib == "LightGBM" else ""
    return ns.get("X_" + part + suffix, ns["X_" + part])


def boot(y, p0, p1, n=1000):
    rng = np.random.RandomState(42)
    y = np.asarray(y)
    rows = []
    for i in range(n):
        while True:
            ix = rng.choice(len(y), len(y), replace=True)
            if len(np.unique(y[ix])) == 2:
                break
        a = metrics(y[ix], p0[ix])
        b = metrics(y[ix], p1[ix])
        r = {"replicate": i}
        for k in a:
            r[k] = (
                (a[k] - b[k]) / a[k] * 100
                if k in ["AUC", "AP"]
                else (b[k] - a[k]) / a[k] * 100
            )
        rows.append(r)
    return pd.DataFrame(rows)


rows = []
cals = []
sensitivity = []
repeated = []
checks = []
datasets = {}
preds = {}
for ds in DS:
    print("DATA", ds, flush=True)
    ns = load_data(ds)
    datasets[ds] = ns
    joblib.dump(
        {
            "X_train": ns["X_train"],
            "X_test": ns["X_test"],
            "y_train": ns["y_train"],
            "y_test": ns["y_test"],
        },
        OUT / f"{ds}_data.joblib",
    )
    y = ns["y_test"]
    preds[ds] = {}
    for lib, short in LIBS.items():
        for reg, key in [("Unconstrained", "uncon"), ("Constrained", "best")] + (
            [("Wrong-sign", "wrong")] if lib == "XGBoost" else []
        ):
            m = joblib.load(ROOT / "models" / ds / f"{short}_{key}.joblib")
            p = m.predict_proba(frame(ns, lib))[:, 1]
            baseline = record(ds, lib, reg, y, p)
            old = pd.read_csv(ROOT / "results" / ds / "raw_metrics_comparison.csv")
            ref = old.loc[old.Model.eq(f"{lib} {reg}")].iloc[0]
            err = max(
                abs(baseline[k] - ref[{"AP": "PR-AUC"}.get(k, k)])
                for k in ["AUC", "AP", "LogLoss", "Brier"]
            )
            checks.append(
                {
                    "dataset": ds,
                    "library": lib,
                    "regime": reg,
                    "max_abs_difference_from_saved_csv": err,
                }
            )
            if err > 2e-5:
                raise RuntimeError(f"Reproduction mismatch {ds} {lib} {reg}: {err}")
            if ds == "taiwan" and reg != "Unconstrained":
                constraints = (
                    CORRECTED
                    if reg == "Constrained"
                    else {k: -v for k, v in CORRECTED.items()}
                )
                revised = fit_model(lib, m, constraints, ns["X_train"].columns)
                t = time.time()
                revised.fit(frame(ns, lib, "train"), ns["y_train"])
                pnew = revised.predict_proba(frame(ns, lib))[:, 1]
                sensitivity.append(
                    record(ds, lib, "Original nine-constraint " + reg, y, p)
                )
                sensitivity.append(
                    record(ds, lib, "Revised six-status " + reg, y, pnew)
                )
                print("REFIT Taiwan", lib, reg, round(time.time() - t, 1), flush=True)
                joblib.dump(revised, OUT / f"taiwan_{short}_{key}_revised.joblib")
                p = pnew
            preds[ds][(lib, reg)] = p
            rows.append(record(ds, lib, reg, y, p))
            cals.append(dict(dataset=ds, library=lib, regime=reg, **cal(y, p)))
            np.savez_compressed(
                OUT / f"{ds}_{short}_{key}_predictions.npz", y=np.asarray(y), p=p
            )
            print("MODEL", ds, lib, reg, metrics(y, p), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(cals).to_csv(OUT / "calibration.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "reproduction_checks.csv", index=False)
    # Conditional fixed-configuration and conservative-specification checks, XGBoost only
    if ds != "lending_club":
        base = joblib.load(ROOT / "models" / ds / "xgb_uncon.joblib")
        const = CORRECTED if ds == "taiwan" else ns["monotone_constraints_best"]
        alt = {"german_credit": GERMAN, "polish_bankruptcy": POLISH}.get(ds, const)
        settings = {"fresh unrestricted": {}, "submitted specification": const}
        if ds == "taiwan":
            settings["original nine-variable specification"] = {
                f"X{i}": 1 for i in [1, 3, 4, 6, 7, 8, 9, 10, 11]
            }
        if ds in ("german_credit", "polish_bankruptcy"):
            settings["conservative specification"] = alt
        for label, c in settings.items():
            label = "Fixed configuration " + label
            m = fit_model("XGBoost", base, c, ns["X_train"].columns)
            m.fit(frame(ns, "XGBoost", "train"), ns["y_train"])
            p = m.predict_proba(frame(ns, "XGBoost"))[:, 1]
            sensitivity.append(record(ds, "XGBoost", label, y, p))
        # Five predeclared splits and a common fixed parameter configuration, no tuning.
        X = ns["X"]
        target = ns["y"]
        target = target.iloc[:, 0] if isinstance(target, pd.DataFrame) else target
        repeat_base = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            reg_lambda=1.0,
            random_state=42,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=2,
            enable_categorical=(ds == "german_credit"),
        )
        for seed in [11, 22, 33, 44, 55]:
            a, b, ya, yb = train_test_split(
                X, target, test_size=0.3, random_state=seed, stratify=target
            )
            if ds == "german_credit":
                for col in ns["CATEGORICAL_FEATURES"]:
                    a[col] = pd.Categorical(a[col], categories=X[col].unique())
                    b[col] = pd.Categorical(b[col], categories=X[col].unique())
            rr = {}
            for regime, c in [("Unconstrained", {}), ("Conservative", alt)]:
                m = fit_model("XGBoost", repeat_base, c, a.columns)
                m.fit(a, ya)
                p = m.predict_proba(b)[:, 1]
                rr[regime] = metrics(yb, p)
                repeated.append(
                    dict(dataset=ds, seed=seed, regime=regime, **rr[regime])
                )
            print("REPEAT", ds, seed, flush=True)
    pd.DataFrame(sensitivity).to_csv(OUT / "sensitivity.csv", index=False)
    pd.DataFrame(repeated).to_csv(OUT / "repeated_splits.csv", index=False)
# all pairwise point estimates and conditional CIs: retained original distributions except corrected Taiwan
main = []
long = []
for ds in DS:
    original = pd.read_csv(ROOT / "results" / ds / "bootstrap_samples_long.csv")
    print("BOOT source cols", ds, original.columns.tolist(), flush=True)
    for lib in LIBS:
        for regime in ["Constrained"] + (["Wrong-sign"] if lib == "XGBoost" else []):
            p0 = preds[ds][(lib, "Unconstrained")]
            p1 = preds[ds][(lib, regime)]
            a = metrics(datasets[ds]["y_test"], p0)
            b = metrics(datasets[ds]["y_test"], p1)
            if ds == "taiwan":
                bd = boot(datasets[ds]["y_test"], p0, p1)
                bd.to_csv(
                    OUT / f"taiwan_{LIBS[lib]}_{regime}_bootstrap.csv", index=False
                )
            else:
                bd = None
            # normalize existing long table after inspecting saved column names
            for metric, k in [
                ("AUC", "auc"),
                ("AP", "pr_auc"),
                ("LogLoss", "logloss"),
                ("Brier", "brier"),
            ]:
                name = lib if regime == "Constrained" else lib + " Wrong-sign"
                if bd is not None:
                    arr = bd[metric].values
                else:
                    valcol = {
                        "AUC": "AUC_PoM",
                        "AP": "PR_AUC_PoM",
                        "LogLoss": "LogLoss_PoM",
                        "Brier": "Brier_PoM",
                    }[metric]
                    arr = (
                        original.loc[original["Library"].eq(name), valcol]
                        .dropna()
                        .to_numpy()
                    )
                    assert len(arr) > 500, (ds, lib, k, original.head())
                pom = (
                    (a[metric] - b[metric]) / a[metric] * 100
                    if metric in ["AUC", "AP"]
                    else (b[metric] - a[metric]) / a[metric] * 100
                )
                lo, hi = np.percentile(arr, [2.5, 97.5])
                main.append(
                    dict(
                        dataset=ds,
                        library=lib,
                        regime=regime,
                        metric=metric,
                        unconstrained=a[metric],
                        constrained=b[metric],
                        absolute_delta=b[metric] - a[metric],
                        pom=pom,
                        ci_low=lo,
                        ci_high=hi,
                        bootstrap_sd=np.std(arr, ddof=1),
                    )
                )
                long.extend(
                    dict(
                        dataset=ds,
                        library=lib,
                        regime=regime,
                        metric=metric,
                        pom=float(v),
                    )
                    for v in arr
                )
pd.DataFrame(main).to_csv(OUT / "comparisons.csv", index=False)
pd.DataFrame(long).to_csv(OUT / "bootstrap_long.csv", index=False)
vers = {
    m: __import__(m).__version__
    for m in [
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "xgboost",
        "lightgbm",
        "catboost",
        "joblib",
    ]
}
(OUT / "environment.json").write_text(json.dumps(vers, indent=2))


A = OUT

rows = []
for lib, short in [("XGBoost", "xgb"), ("LightGBM", "lgb"), ("CatBoost", "cb")]:
    for reg, key in [("Unconstrained", "uncon"), ("Constrained", "best")]:
        with np.load(A / f"lending_club_{short}_{key}_predictions.npz") as data:
            rows.append(
                dict(
                    library=lib,
                    regime=reg,
                    observed=data["y"].mean(),
                    predicted=data["p"].astype(float).mean(),
                )
            )
pd.DataFrame(rows).to_csv(A / "lending_means.csv", index=False)

F = A / "figures"
F.mkdir(exist_ok=True)
DN = ["Taiwan", "Polish", "German", "GMSC", "Lending Club"]
LIBS = ["XGBoost", "LightGBM", "CatBoost"]
colors = ["#24628D", "#B6772F", "#43806A"]
R = pd.read_csv(A / "repeated_splits.csv")
# calculate per-split paired differences; do not treat overlapping partitions as independent inferential units
rr = []
for (ds, seed), g in R.groupby(["dataset", "seed"]):
    u = g[g.regime == "Unconstrained"].iloc[0]
    v = g[g.regime == "Conservative"].iloc[0]
    for metric in ["AUC", "AP", "LogLoss", "Brier"]:
        rr.append(
            dict(
                dataset=ds,
                seed=seed,
                metric=metric,
                absolute_delta=v[metric] - u[metric],
                pom=(u[metric] - v[metric]) / u[metric] * 100
                if metric in ["AUC", "AP"]
                else (v[metric] - u[metric]) / u[metric] * 100,
            )
        )
rr = pd.DataFrame(rr)
rr.to_csv(A / "repeated_differences.csv", index=False)
rr.groupby(["dataset", "metric"]).agg(
    n=("pom", "size"),
    pom_mean=("pom", "mean"),
    pom_min=("pom", "min"),
    pom_max=("pom", "max"),
    delta_mean=("absolute_delta", "mean"),
).reset_index().to_csv(A / "repeated_summary.csv", index=False)
plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 210,
    }
)
# Reliability plot per dataset; three library panels, quantile bins.
for ds, title in zip(DS, DN):
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
    for ax, lib in zip(axes, LIBS):
        short = {"XGBoost": "xgb", "LightGBM": "lgb", "CatBoost": "cb"}[lib]
        for reg, key, col in [
            ("Unconstrained", "uncon", colors[0]),
            ("Constrained", "best", colors[2]),
        ]:
            pp = np.load(A / f"{ds}_{short}_{key}_predictions.npz")
            obs, mean = calibration_curve(
                pp["y"], pp["p"], n_bins=10, strategy="quantile"
            )
            ax.plot(mean, obs, "o-", ms=3, lw=1, label=reg, color=col)
        ax.plot([0, 1], [0, 1], ls="--", c="gray", lw=0.8)
        ax.set(xlim=(0, 1), ylim=(0, 1), title=lib, xlabel="Mean predicted PD")
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("Observed default frequency")
    axes[-1].legend(fontsize=7, frameon=False)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(F / f"calibration_{ds}.png", bbox_inches="tight")
    plt.close(fig)
print("FINISHED", flush=True)
