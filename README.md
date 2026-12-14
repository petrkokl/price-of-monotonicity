# What's the Price of Monotonicity?

A Multi-Dataset Benchmark of Monotone-Constrained Gradient Boosting for Credit Probability of Default

## Overview

This repository contains code and results for a study quantifying the **Price of Monotonicity (PoM)**—the performance trade-off of imposing monotonicity constraints on gradient boosting models for credit risk prediction. We evaluate unconstrained vs. monotone-constrained models across five public credit datasets using XGBoost, LightGBM, and CatBoost.

## Accepted paper (IJDMMM-342700)

[Revision code and results](paper/) accompany the accepted manuscript. The original scripts, spreadsheet and figures below use nine Taiwan restrictions. The paper retains the selected settings and refits with six repayment-status restrictions (X6–X11). Use [comparisons.csv](paper/results/comparisons.csv) for Table 7 (Constrained rows). The five-split checks use two German and nine Polish restrictions, compared with four and 41 in the main analysis.

Run `python paper/verify.py` with NumPy and pandas to check the saved results without training. For a full rebuild, install `paper/requirements.txt` in a fresh Python 3.12 environment, run all five numbered scripts from the repository root, then run the following commands. The recorded versions cover the revision. Historical training versions are incomplete, so refitting may change scores.

```bash
python paper/rebuild.py
python paper/replot.py --source . --output outputs
python paper/verify.py outputs/analysis
```

## Original benchmark

```bash
# Install dependencies
pip install -r requirements.txt

# Run analysis for a dataset (e.g., Taiwan Credit)
python 01-pk-taiwan.py

# Generate aggregated results (after running all datasets)
python aggregate_tables.py
python aggregate_plots.py
```

## Repository Contents

- **Code**: Analysis scripts (`01-pk-*.py`, `aggregate_*.py`) and core functions (`monotonicity_core.py`)
- **Results**: Aggregated tables in `results/aggregated/aggregated_tables.xlsx`
- **Figures**: Publication-ready figures in `figures/aggregated/` (PNG + PDF)

## Datasets

1. Taiwan Credit (UCI)
2. Polish Bankruptcy (UCI)
3. German Credit (UCI)
4. Give Me Some Credit (OpenML)
5. Lending Club (Zenodo)

The first three scripts retrieve UCI data. Place the [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit/data) training file at `data/give_me_some_credit/cs-training.csv` and the [Lending Club](https://doi.org/10.5281/zenodo.11295916) file at `data/lending_club/LC_loans_granting_model_dataset.csv` before running the last two scripts.

## Citation

Petr Koklev. “What’s the Price of Monotonicity? A Multi-Dataset Benchmark of Monotone-Constrained Gradient Boosting for Credit PD.” Accepted for publication in the *International Journal of Data Mining, Modelling and Management*.

## License

MIT License - see `LICENSE` file.
