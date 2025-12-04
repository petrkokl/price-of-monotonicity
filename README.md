# What's the Price of Monotonicity?

A Multi-Dataset Benchmark of Monotone-Constrained Gradient Boosting for Credit Probability of Default

## Overview

This repository contains code and results for a study quantifying the **Price of Monotonicity (PoM)**—the performance trade-off of imposing monotonicity constraints on gradient boosting models for credit risk prediction. We evaluate unconstrained vs. monotone-constrained models across five public credit datasets using XGBoost, LightGBM, and CatBoost.

## Quick Start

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

Scripts automatically download datasets when needed.

## Citation

```bibtex
@article{koklev2025price,
  title={What's the Price of Monotonicity? A Multi-Dataset Benchmark of Monotone-Constrained Gradient Boosting for Credit PD},
  author={Koklev, Petr},
  journal={[Journal Name]},
  year={2025}
}
```

## License

MIT License - see `LICENSE` file.
