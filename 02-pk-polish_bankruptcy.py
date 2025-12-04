# %%
import random
import numpy as np
import catboost as cb
import lightgbm as lgb
import xgboost as xgb
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo
import pandas as pd
import json
from pathlib import Path
from monotonicity_core import (
    get_or_train_model,
    calculate_metrics,
    calculate_pom,
    paired_bootstrap,
    plot_pom_violin,
    plot_reliability_grid,
    plot_ice_pdp_custom,
    print_bootstrap_report,
    bootstrap_result_to_row,
    bootstrap_summary_to_df,
    samples_to_long,
)
# %%

BASE_DIR = Path(__file__).resolve().parent
# %%
MODELS_DIR = BASE_DIR / 'models' / 'polish_bankruptcy'
MODELS_DIR.mkdir(parents=True, exist_ok=True)

FORCE_RETRAIN = False
TRAIN_IF_MISSING = True
# %%
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
# %%
polish_companies_bankruptcy = fetch_ucirepo(id=365)
X = polish_companies_bankruptcy.data.features
y = polish_companies_bankruptcy.data.targets 
# %%
df = (pd.concat([X, y], axis=1)
 .query("year == 3")
 .rename(columns={"class": "Y"})
 .drop(columns=["year"])
 .reset_index(drop=True)
)

feature_columns = [col for col in df.columns if col != "Y"]
X, y = df[feature_columns], df[["Y"]]
# %%
X_train, X_test, y_train, y_test = train_test_split(X, y['Y'],
                                                    test_size=0.3,
                                                    random_state=42,
                                                    stratify=y['Y'])
# %%
dataset_summary = pd.DataFrame([{
    'Dataset': 'Polish Bankruptcy',
    'Description': 'Polish companies bankruptcy 3rd year (UCI)',
    'n_train': int(len(X_train)),
    'n_test': int(len(X_test)),
    'n_features': int(X.shape[1]),
    'positive_rate': float(y['Y'].mean()),
    'Split': 'Stratified 70/30',
    'Temporal': 'No',
    'Source': 'UCI (id=365)',
}])

print("\nDataset summary:")
print(dataset_summary.to_string(index=False))
# %%
monotone_constraints_best = {
    "A1": -1, # net profit / total assets 
    "A2":  1, # total liabilities / total assets 
    "A3": -1, # working capital / total assets
    "A4": -1, # current assets / short-term liabilities
    "A5": -1,  # [(cash + short-term securities + receivables - short-term liabilities) / (operating expenses - depreciation)] * 365
    "A6": -1, # retained earnings / total assets
    "A7": -1, # EBIT / total assets
    "A8": -1, # book value of equity / total liabilities
    "A9": -1, # sales / total assets
    "A10": -1, # equity / total assets
    "A12": -1, # gross profit / short-term liabilities
    "A13": -1, # (gross profit + depreciation) / sales
    "A14": -1, # (gross profit + interest) / total assets
    "A16": -1, # (gross profit + depreciation) / total liabilities
    "A17": -1, # total assets / total liabilities
    "A18": -1, # gross profit / total assets
    "A19": -1, # gross profit / sales
    "A22": -1, # profit on operating activities / total assets
    "A23": -1, # net profit / sales
    "A24": -1, # gross profit (in 3 years) / total assets
    "A26": -1, # (net profit + depreciation) / total liabilities
    "A27": -1, # profit on operating activities / financial expenses
    "A29": -1, # logarithm of total assets
    "A30":  1, # (total liabilities - cash) / sales
    "A35": -1,  # profit on sales / total assets
    "A36": -1, # total sales / total assets
    "A37": -1, # (current assets - inventories) / long-term liabilities
    "A39": -1, # profit on sales / sales
    "A40": -1, # (current assets - inventory - receivables) / short-term liabilities
    "A42": -1, # profit on operating activities / sales
    "A46": -1, # (current assets - inventory) / short-term liabilities
    "A48": -1, # EBITDA (profit on operating activities - depreciation) / total assets
    "A49": -1, # EBITDA (profit on operating activities - depreciation) / sales
    "A50": -1, # current assets / total liabilities
    "A51":  1, # short-term liabilities / total assets
    "A55": -1, # working capital
    "A56": -1,  # (sales - cost of products sold) / sales
    "A58":  1,  # total costs / total sales
    "A59":  1,  # long-term liabilities / equity
    "A60": -1, # sales / inventory
    "A64": -1, # sales / fixed assets
}
# 

# %%
# Comprehensive grid search parameters
# Expanded, representative grids with equal search-space size across libraries (5^4 = 625 combos)
param_grid_xgb = {
    'learning_rate': [0.01, 0.03, 0.05, 0.1, 0.2],
    'n_estimators': [200, 500, 1000, 1500, 2000],
    # Choose 5 values to keep parity; spans shallow→deeper with aligned max capacity
    'max_depth': [3, 5, 6, 8, 9],
    'reg_lambda': [0.0, 0.1, 1.0, 5.0, 10.0],
}

param_grid_lgb = {
    'learning_rate': [0.01, 0.03, 0.05, 0.1, 0.2],
    'n_estimators': [200, 500, 1000, 1500, 2000],
    # 5 values; aligns upper capacity with ~512 leaves
    'num_leaves': [31, 63, 127, 255, 511],
    'min_child_samples': [10, 20, 30, 50, 100],
}

param_grid_cb = {
    'learning_rate': [0.01, 0.03, 0.05, 0.1, 0.2],
    'n_estimators': [200, 500, 1000, 1500, 2000],  # alias of 'iterations'
    'depth': [4, 5, 6, 8, 9],
    'l2_leaf_reg': [1.0, 3.0, 5.0, 10.0, 20.0],
}

# %%
# Model 1: Unconstrained XGBoost (load-or-train)
best_xgb_uncon, _ = get_or_train_model(
    name='xgb_uncon',
    base_estimator=xgb.XGBClassifier(random_state=SEED, eval_metric='logloss', n_jobs=-1),
    param_grid=param_grid_xgb,
    X_tr=X_train,
    y_tr=y_train,
    models_dir=MODELS_DIR,
    force_retrain=FORCE_RETRAIN,
    train_if_missing=TRAIN_IF_MISSING,
)

# Predictions
y_proba_uncon = best_xgb_uncon.predict_proba(X_test)[:, 1]

# Validate constraints (XGB unconstrained): should be empty/None
try:
    print(f"XGBoost Unconstrained - monotone_constraints: {best_xgb_uncon.get_xgb_params().get('monotone_constraints', None)}")
except Exception as e:
    print(f"XGBoost Unconstrained - could not read constraints: {e}")

# %%
# Model 2: Best Monotone Constraints XGBoost (load-or-train)
best_xgb_best, _ = get_or_train_model(
    name='xgb_best',
    base_estimator=xgb.XGBClassifier(random_state=SEED, eval_metric='logloss', n_jobs=-1,
                                     monotone_constraints=monotone_constraints_best),
    param_grid=param_grid_xgb,
    X_tr=X_train,
    y_tr=y_train,
    models_dir=MODELS_DIR,
    force_retrain=FORCE_RETRAIN,
    train_if_missing=TRAIN_IF_MISSING,
)

# Predictions
y_proba_best = best_xgb_best.predict_proba(X_test)[:, 1]

# Validate constraints (XGB constrained)
try:
    constraints = best_xgb_best.get_xgb_params().get('monotone_constraints', None)
    print(f"XGBoost Constrained - monotone_constraints set? {'yes' if constraints else 'no'} -> {constraints}")
except Exception as e:
    print(f"XGBoost Constrained - could not read constraints: {e}")

# %%
# XGBoost ablation (wrong sign) — always run
wrong_constraints = {feat: -int(sign) for feat, sign in monotone_constraints_best.items()}
best_xgb_wrong, _ = get_or_train_model(
    name='xgb_wrong',
    base_estimator=xgb.XGBClassifier(random_state=SEED, eval_metric='logloss', n_jobs=-1,
                                     monotone_constraints=wrong_constraints),
    param_grid=param_grid_xgb,
    X_tr=X_train,
    y_tr=y_train,
    models_dir=MODELS_DIR,
    force_retrain=FORCE_RETRAIN,
    train_if_missing=TRAIN_IF_MISSING,
)
y_proba_wrong = best_xgb_wrong.predict_proba(X_test)[:, 1]
try:
    print(f"XGBoost Wrong-sign - monotone_constraints set? {'yes' if best_xgb_wrong.get_xgb_params().get('monotone_constraints', None) else 'no'} -> {best_xgb_wrong.get_xgb_params().get('monotone_constraints', None)}")
except Exception as e:
    print(f"XGBoost Wrong-sign - could not read constraints: {e}")

# %%
# LightGBM Models

# LightGBM Unconstrained (load-or-train)
best_lgb_uncon, _ = get_or_train_model(
    name='lgb_uncon',
    base_estimator=lgb.LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1, deterministic=True),
    param_grid=param_grid_lgb,
    X_tr=X_train,
    y_tr=y_train,
    models_dir=MODELS_DIR,
    force_retrain=FORCE_RETRAIN,
    train_if_missing=TRAIN_IF_MISSING,
)
y_proba_lgb_uncon = best_lgb_uncon.predict_proba(X_test)[:, 1]

# LightGBM Constrained
# Convert constraints to LightGBM format (list of ints)
lgb_constraints = []
for feature in X.columns:
    if feature in monotone_constraints_best:
        lgb_constraints.append(monotone_constraints_best[feature])
    else:
        lgb_constraints.append(0)

best_lgb_best, _ = get_or_train_model(
    name='lgb_best',
    base_estimator=lgb.LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1,
                                      deterministic=True, monotone_constraints=lgb_constraints),
    param_grid=param_grid_lgb,
    X_tr=X_train,
    y_tr=y_train,
    models_dir=MODELS_DIR,
    force_retrain=FORCE_RETRAIN,
    train_if_missing=TRAIN_IF_MISSING,
)
y_proba_lgb_best = best_lgb_best.predict_proba(X_test)[:, 1]

# Validate constraints (LightGBM)
try:
    print(f"LightGBM Unconstrained - monotone_constraints (get_params): {best_lgb_uncon.get_params().get('monotone_constraints', None)}")
    booster = getattr(best_lgb_uncon, 'booster_', None)
    print(f"LightGBM Unconstrained - monotone_constraints (booster.params): {booster.params.get('monotone_constraints', None) if booster is not None else None}")
except Exception as e:
    print(f"LightGBM Unconstrained - could not read constraints: {e}")
try:
    print(f"LightGBM Constrained - monotone_constraints (get_params): {best_lgb_best.get_params().get('monotone_constraints', None)}")
    booster = getattr(best_lgb_best, 'booster_', None)
    print(f"LightGBM Constrained - monotone_constraints (booster.params): {booster.params.get('monotone_constraints', None) if booster is not None else None}")
except Exception as e:
    print(f"LightGBM Constrained - could not read constraints: {e}")

# %%
# CatBoost Models

# CatBoost Unconstrained (load-or-train)
best_cb_uncon, _ = get_or_train_model(
    name='cb_uncon',
    base_estimator=cb.CatBoostClassifier(random_seed=SEED, verbose=False, allow_writing_files=False),
    param_grid=param_grid_cb,
    X_tr=X_train,
    y_tr=y_train,
    models_dir=MODELS_DIR,
    force_retrain=FORCE_RETRAIN,
    train_if_missing=TRAIN_IF_MISSING,
)
y_proba_cb_uncon = best_cb_uncon.predict_proba(X_test)[:, 1]

# CatBoost Constrained
best_cb_best, _ = get_or_train_model(
    name='cb_best',
    base_estimator=cb.CatBoostClassifier(random_seed=SEED, verbose=False, allow_writing_files=False,
                                monotone_constraints=monotone_constraints_best),
    param_grid=param_grid_cb,
    X_tr=X_train,
    y_tr=y_train,
    models_dir=MODELS_DIR,
    force_retrain=FORCE_RETRAIN,
    train_if_missing=TRAIN_IF_MISSING,
)
y_proba_cb_best = best_cb_best.predict_proba(X_test)[:, 1]

# Validate constraints (CatBoost)
try:
    print(f"CatBoost Unconstrained - monotone_constraints: {best_cb_uncon.get_all_params().get('monotone_constraints', None)}")
except Exception as e:
    print(f"CatBoost Unconstrained - could not read constraints: {e}")
try:
    print(f"CatBoost Constrained - monotone_constraints: {best_cb_best.get_all_params().get('monotone_constraints', None)}")
except Exception as e:
    print(f"CatBoost Constrained - could not read constraints: {e}")


# %%
# Calculate metrics for all models
metrics_xgb_uncon = calculate_metrics(y_test, y_proba_uncon, "XGBoost Unconstrained")
metrics_xgb_best = calculate_metrics(y_test, y_proba_best, "XGBoost Constrained")
metrics_lgb_uncon = calculate_metrics(y_test, y_proba_lgb_uncon, "LightGBM Unconstrained")
metrics_lgb_best = calculate_metrics(y_test, y_proba_lgb_best, "LightGBM Constrained")
metrics_cb_uncon = calculate_metrics(y_test, y_proba_cb_uncon, "CatBoost Unconstrained")
metrics_cb_best = calculate_metrics(y_test, y_proba_cb_best, "CatBoost Constrained")

# Metrics for wrong-sign ablation
metrics_xgb_wrong = calculate_metrics(y_test, y_proba_wrong, "XGBoost Wrong-sign")

# Create comparison DataFrame
results_df = pd.DataFrame([
    metrics_xgb_uncon, metrics_xgb_best, metrics_xgb_wrong,
    metrics_lgb_uncon, metrics_lgb_best,
    metrics_cb_uncon, metrics_cb_best
])

print(results_df.round(4))

# %%

# Calculate PoM for all libraries
pom_xgb = calculate_pom(metrics_xgb_uncon, metrics_xgb_best, "XGBoost")
pom_xgb_wrong = calculate_pom(metrics_xgb_uncon, metrics_xgb_wrong, "XGBoost (wrong vs uncon)")
pom_lgb = calculate_pom(metrics_lgb_uncon, metrics_lgb_best, "LightGBM")
pom_cb = calculate_pom(metrics_cb_uncon, metrics_cb_best, "CatBoost")


# Create comprehensive PoM comparison
pom_results = pd.DataFrame([pom_xgb, pom_xgb_wrong, pom_lgb, pom_cb])
print(pom_results.round(4))

# %%

# %%
# Run paired bootstrap for all libraries (return samples for violin plots)
bootstrap_xgb = paired_bootstrap(y_test, y_proba_uncon, y_proba_best, return_samples=True)
bootstrap_lgb = paired_bootstrap(y_test, y_proba_lgb_uncon, y_proba_lgb_best, return_samples=True)
bootstrap_cb = paired_bootstrap(y_test, y_proba_cb_uncon, y_proba_cb_best, return_samples=True)
bootstrap_xgb_wrong = paired_bootstrap(y_test, y_proba_uncon, y_proba_wrong, return_samples=True)

# %%
print_bootstrap_report("XGBoost", bootstrap_xgb)
print_bootstrap_report("LightGBM", bootstrap_lgb)
print_bootstrap_report("CatBoost", bootstrap_cb)
print_bootstrap_report("XGBoost Wrong-sign", bootstrap_xgb_wrong)

print("\nNote: [CI≠0] indicates the 95% CI excludes 0 (statistically detectable effect).")

# %%
# Build main results table with PoM mean and 95% CI (no p-values)
main_table = pd.DataFrame([
    bootstrap_result_to_row("XGBoost", bootstrap_xgb),
    bootstrap_result_to_row("XGBoost Wrong-sign", bootstrap_xgb_wrong),
    bootstrap_result_to_row("LightGBM", bootstrap_lgb),
    bootstrap_result_to_row("CatBoost", bootstrap_cb),
])

print("\nMain PoM results table (means, 95% CIs):")
print(main_table.round(4).to_string(index=False))
# %%



# PoM violin plots across libraries (AUC and Brier)
_bootstrap_map = {
    'XGBoost': bootstrap_xgb,
    'XGBoost Wrong-sign': bootstrap_xgb_wrong,
    'LightGBM': bootstrap_lgb,
    'CatBoost': bootstrap_cb,
}
plot_pom_violin(_bootstrap_map, out_path_prefix='polish_bankruptcy', subdirs=['polish_bankruptcy'])

# Reliability diagrams: one figure with 4 subplots
_reliability_panels = [
    ('XGBoost', {
        'Unconstrained': y_proba_uncon,
        'Constrained': y_proba_best,
    }),
    ('XGBoost Wrong-sign', {
        'Unconstrained': y_proba_uncon,
        'Wrong-sign': y_proba_wrong,
    }),
    ('LightGBM', {
        'Unconstrained': y_proba_lgb_uncon,
        'Constrained': y_proba_lgb_best,
    }),
    ('CatBoost', {
        'Unconstrained': y_proba_cb_uncon,
        'Constrained': y_proba_cb_best,
    }),
]
plot_reliability_grid(y_test, _reliability_panels, out_path_prefix='polish_bankruptcy', subdirs=['polish_bankruptcy'])

# ICE/PDP for a couple of constrained features with XGBoost
_constrained_feats = ["A59", "A60", "A64"]  # Key financial ratios

# Human-friendly descriptions
_feat_desc = {
    "A1": "Net profit / total assets (ROA)",
    "A2": "Total liabilities / total assets (debt ratio)",
    "A3": "Working capital / total assets",
    "A4": "Current assets / short-term liabilities",
    "A5": "Cash flow coverage ratio",
    "A6": "Retained earnings / total assets",
    "A7": "EBIT / total assets",
    "A8": "Book value of equity / total liabilities",
    "A9": "Sales / total assets (asset turnover)",
    "A10": "Equity / total assets",
    "A12": "Gross profit / short-term liabilities",
    "A13": "(Gross profit + depreciation) / sales",
    "A14": "(Gross profit + interest) / total assets",
    "A16": "(Gross profit + depreciation) / total liabilities",
    "A17": "Total assets / total liabilities",
    "A18": "Gross profit / total assets",
    "A19": "Gross profit / sales",
    "A20": "Inventory turnover in days",
    "A22": "Profit on operating activities / total assets",
    "A23": "Net profit / sales",
    "A24": "Gross profit (3 years) / total assets",
    "A26": "(Net profit + depreciation) / total liabilities",
    "A27": "Profit on operating activities / financial expenses",
    "A29": "Logarithm of total assets (size)",
    "A30": "(Total liabilities - cash) / sales",
    "A35": "Profit on sales / total assets",
    "A36": "Total sales / total assets",
    "A37": "(Current assets - inventories) / long-term liabilities",
    "A39": "Profit on sales / sales",
    "A40": "(Current assets - inventory - receivables) / short-term liabilities",
    "A42": "Profit on operating activities / sales",
    "A46": "(Current assets - inventory) / short-term liabilities",
    "A51": "Short-term liabilities / total assets",
    "A55": "Working capital",
    "A56": "(Sales - cost of products sold) / sales",
    "A58": "Total costs / total sales",
    "A59": "Long-term liabilities / equity",
    "A60": "Sales / inventory",
    "A64": "Sales / fixed assets",
}

plot_ice_pdp_custom(best_xgb_uncon, best_xgb_best, X, _constrained_feats,
                    model_label='XGBoost', out_path_prefix='polish_bankruptcy_xgb', subdirs=['polish_bankruptcy'],
                    feature_desc_map=_feat_desc, grid_resolution=60, num_ice=300)

# Optional: generate ICE/PDP for many features (batch pages) so you can pick best
GENERATE_ALL_ICE_PDP = True
if GENERATE_ALL_ICE_PDP:
    from monotonicity_core import batch_plot_ice_pdp
    # XGBoost
    batch_plot_ice_pdp(best_xgb_uncon, best_xgb_best, X, list(X.columns),
                       model_label='XGBoost', out_path_prefix='polish_bankruptcy_xgb_all', subdirs=['polish_bankruptcy'],
                       feature_desc_map=_feat_desc, grid_resolution=60, num_ice=250, chunk_size=6)
    # LightGBM
    batch_plot_ice_pdp(best_lgb_uncon, best_lgb_best, X, list(X.columns),
                       model_label='LightGBM', out_path_prefix='polish_bankruptcy_lgb_all', subdirs=['polish_bankruptcy'],
                       feature_desc_map=None, grid_resolution=60, num_ice=250, chunk_size=6)
    # CatBoost
    batch_plot_ice_pdp(best_cb_uncon, best_cb_best, X, list(X.columns),
                       model_label='CatBoost', out_path_prefix='polish_bankruptcy_cb_all', subdirs=['polish_bankruptcy'],
                       feature_desc_map=None, grid_resolution=60, num_ice=250, chunk_size=6)
# %%
# %%
# Save structured results for paper writing
RESULTS_DIR = BASE_DIR / 'results' / 'polish_bankruptcy'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# 1) Dataset summary (Table 1)
dataset_summary.to_csv(RESULTS_DIR / 'dataset_summary.csv', index=False)

# 2) Main PoM results table (means, SE, 95% CI) (Table 2)
main_table.round(6).to_csv(RESULTS_DIR / 'pom_results_table.csv', index=False)

# 3) Raw metrics comparison for all models
results_df.round(6).to_csv(RESULTS_DIR / 'raw_metrics_comparison.csv', index=False)

# 4) Bootstrap summary table (per-library means/SE/CIs, one row per library)
_bootstrap_summary_df = pd.concat([
    bootstrap_summary_to_df('XGBoost', bootstrap_xgb),
    bootstrap_summary_to_df('XGBoost Wrong-sign', bootstrap_xgb_wrong),
    bootstrap_summary_to_df('LightGBM', bootstrap_lgb),
    bootstrap_summary_to_df('CatBoost', bootstrap_cb),
], ignore_index=True)
_bootstrap_summary_df.round(6).to_csv(RESULTS_DIR / 'pom_bootstrap_summary.csv', index=False)

# 5) Bootstrap raw samples (long format, for custom plots/stats if needed)
_bootstrap_long = pd.concat([
    samples_to_long('XGBoost', bootstrap_xgb),
    samples_to_long('XGBoost Wrong-sign', bootstrap_xgb_wrong),
    samples_to_long('LightGBM', bootstrap_lgb),
    samples_to_long('CatBoost', bootstrap_cb),
], ignore_index=True)
_bootstrap_long.to_csv(RESULTS_DIR / 'bootstrap_samples_long.csv', index=False)

# 6) Monotone constraints specification (feature -> sign)
constraints_spec = pd.DataFrame([{'Feature': f, 'Constraint': s} for f, s in monotone_constraints_best.items()])
constraints_spec.to_csv(RESULTS_DIR / 'monotone_constraints_spec.csv', index=False)

# 7) Best hyperparameters per fitted model
_hyperparams = []
for name, model in [
    ('XGBoost Unconstrained', best_xgb_uncon),
    ('XGBoost Constrained', best_xgb_best),
    ('XGBoost Wrong-sign', best_xgb_wrong),
    ('LightGBM Unconstrained', best_lgb_uncon),
    ('LightGBM Constrained', best_lgb_best),
    ('CatBoost Unconstrained', best_cb_uncon),
    ('CatBoost Constrained', best_cb_best),
]:
    p = model.get_params()
    p = {k: (str(v) if isinstance(v, (list, dict, tuple)) else v) for k, v in p.items()}
    p['Model'] = name
    _hyperparams.append(p)
pd.DataFrame(_hyperparams).to_csv(RESULTS_DIR / 'best_hyperparameters.csv', index=False)

# 8) Run-level summary JSON for easy copy/paste
summary = {
    'dataset': 'Polish Bankruptcy',
    'seed': SEED,
    'n_samples': int(len(X)),
    'n_features': int(X.shape[1]),
    'positive_rate': float(y['Y'].mean()),
    'temporal': False,
}
with open(RESULTS_DIR / 'summary_statistics.json', 'w') as f:
    json.dump(summary, f, indent=2)

print(f"Saved structured results to {RESULTS_DIR}")# %%
# %%
