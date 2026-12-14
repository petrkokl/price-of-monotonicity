"""Recompute the reported contrasts from aggregate data, without training."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results"


def read(name):
    path = root / (name + ".csv")
    return pd.read_csv(path if path.exists() else path.with_suffix(".csv.gz"))


def check(x, y):
    np.testing.assert_allclose(x, y, atol=1e-10, rtol=1e-9)


def pom(metric, u, c):
    return (c - u) / u * (-100 if metric in ("AUC", "AP") else 100)


scores = read("metrics").set_index(["dataset", "library", "regime"])
draws = read("bootstrap_long").groupby(["dataset", "library", "regime", "metric"]).pom
comparisons = read("comparisons")
assert len(scores) == 35 and len(comparisons) == len(draws) == 80
for r in comparisons.itertuples():
    key = r.dataset, r.library, r.regime
    u = scores.loc[(r.dataset, r.library, "Unconstrained"), r.metric]
    c = scores.loc[key, r.metric]
    b = draws.get_group((*key, r.metric))
    assert len(b) == 1000
    check(
        [u, c, c - u, pom(r.metric, u, c), *np.percentile(b, [2.5, 97.5]), b.std()],
        [
            r.unconstrained,
            r.constrained,
            r.absolute_delta,
            r.pom,
            r.ci_low,
            r.ci_high,
            r.bootstrap_sd,
        ],
    )
splits = read("repeated_splits")
summary = read("repeated_summary")
assert len(splits) == 40 and len(summary) == 16
for r in summary.itertuples():
    g = splits[splits.dataset == r.dataset].pivot(
        index="seed", columns="regime", values=r.metric
    )
    assert list(g.index) == [11, 22, 33, 44, 55]
    v = pom(r.metric, g.Unconstrained, g.Conservative)
    check(
        [v.mean(), v.min(), v.max(), (g.Conservative - g.Unconstrained).mean()],
        [r.pom_mean, r.pom_min, r.pom_max, r.delta_mean],
    )
s = read("sensitivity")
fixed = s[s.regime.str.startswith("Fixed configuration")]
assert len(fixed) == 11
for ds, g in fixed.groupby("dataset"):
    u = g[g.regime.str.endswith("fresh unrestricted")].iloc[0]
    for v in g.itertuples():
        if v.regime != u.regime:
            print(
                ds,
                v.regime,
                "AUC %.3f%% Brier %.3f%%"
                % (pom("AUC", u.AUC, v.AUC), pom("Brier", u.Brier, v.Brier)),
            )
lc = read("lending_means")
assert len(lc) == 6 and (lc.observed > lc.predicted).all()
assert read("calibration").converged.all()
assert read("reproduction_checks").max_abs_difference_from_saved_csv.max() < 2e-5
print(
    "Verified 80 contrasts and bootstrap intervals, 16 split summaries and Lending Club underprediction."
)
