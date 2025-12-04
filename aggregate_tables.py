# %%
import pandas as pd
from pathlib import Path

# %%
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / 'results'

# %%
# Aggregate tables from all datasets

# %%
# 1. Dataset summary (Table 1)
dataset_dirs = ['taiwan', 'polish_bankruptcy', 'german_credit', 'give_me_some_credit', 'lending_club']

# Read and combine all dataset summaries
dataset_summaries = []
for dataset_dir in dataset_dirs:
    summary_path = RESULTS_DIR / dataset_dir / 'dataset_summary.csv'
    if summary_path.exists():
        df = pd.read_csv(summary_path)
        dataset_summaries.append(df)
    else:
        print(f"Warning: {summary_path} not found")

# Combine into single table
table1 = pd.concat(dataset_summaries, ignore_index=True)

# Rename columns for paper (clearer, more descriptive)
table1 = table1.rename(columns={
    'n_train': 'Train Size',
    'n_test': 'Test Size',
    'n_features': 'Features',
    'positive_rate': 'Default Rate',
    'Split': 'Train/Test Split',
    'Temporal': 'Temporal Split',
})

# %%
# 2. PoM results table (main experimental results)
# Map directory names to dataset names
dataset_name_map = {
    'taiwan': 'Taiwan Credit',
    'polish_bankruptcy': 'Polish Bankruptcy',
    'german_credit': 'German Credit (Statlog)',
    'give_me_some_credit': 'Give Me Some Credit',
    'lending_club': 'Lending Club (Zenodo)',
}

# Read and combine all PoM results tables
pom_results = []
for dataset_dir in dataset_dirs:
    pom_path = RESULTS_DIR / dataset_dir / 'pom_results_table.csv'
    if pom_path.exists():
        df = pd.read_csv(pom_path)
        # Add dataset column
        df.insert(0, 'Dataset', dataset_name_map.get(dataset_dir, dataset_dir))
        pom_results.append(df)
    else:
        print(f"Warning: {pom_path} not found")

# Combine into single table with multi-index
table2 = pd.concat(pom_results, ignore_index=True).set_index(["Dataset", "Library"])

# %%
# 3. Raw metrics comparison (absolute performance metrics)
raw_metrics = []
for dataset_dir in dataset_dirs:
    metrics_path = RESULTS_DIR / dataset_dir / 'raw_metrics_comparison.csv'
    if metrics_path.exists():
        df = pd.read_csv(metrics_path)
        # Add dataset column
        df.insert(0, 'Dataset', dataset_name_map.get(dataset_dir, dataset_dir))
        raw_metrics.append(df)
    else:
        print(f"Warning: {metrics_path} not found")

# Combine into single table with multi-index
table3 = pd.concat(raw_metrics, ignore_index=True).set_index(["Dataset", "Model"])

# %%
# 4. Monotone constraints specification (hybrid: summary + examples)
constraints_spec = []
for dataset_dir in dataset_dirs:
    constraints_path = RESULTS_DIR / dataset_dir / 'monotone_constraints_spec.csv'
    if constraints_path.exists():
        df = pd.read_csv(constraints_path)
        # Add dataset column
        df.insert(0, 'Dataset', dataset_name_map.get(dataset_dir, dataset_dir))
        constraints_spec.append(df)
    else:
        print(f"Warning: {constraints_path} not found")

# Combine full table for summary
constraints_full = pd.concat(constraints_spec, ignore_index=True)

# Part A: Summary statistics per dataset
summary_data = []
for dataset in constraints_full['Dataset'].unique():
    dataset_df = constraints_full[constraints_full['Dataset'] == dataset]
    n_total = len(dataset_df)
    n_increasing = len(dataset_df[dataset_df['Constraint'] == 1])
    n_decreasing = len(dataset_df[dataset_df['Constraint'] == -1])
    summary_data.append({
        'Dataset': dataset,
        'Total Constrained Features': n_total,
        'Increasing (+1)': n_increasing,
        'Decreasing (-1)': n_decreasing,
    })
table4a = pd.DataFrame(summary_data).set_index('Dataset')

# Part B: All constrained features with descriptions and economic reasoning
# Complete mapping of all constrained features with descriptions and economic reasoning
all_constrained_features = {
    'Taiwan Credit': {
        'X1': ('Credit amount', 'Larger credit limits/exposure correlate with higher absolute default risk'),
        'X3': ('Education level', 'Lower education often associates with higher probability of default'),
        'X4': ('Marital status', 'Single/other groups exhibit higher PD vs married on average'),
        'X6': ('Repayment status (month 1)', 'More payment delays indicate worse payment history and higher default risk'),
        'X7': ('Repayment status (month 2)', 'More payment delays indicate worse payment history and higher default risk'),
        'X8': ('Repayment status (month 3)', 'More payment delays indicate worse payment history and higher default risk'),
        'X9': ('Repayment status (month 4)', 'More payment delays indicate worse payment history and higher default risk'),
        'X10': ('Repayment status (month 5)', 'More payment delays indicate worse payment history and higher default risk'),
        'X11': ('Repayment status (month 6)', 'More payment delays indicate worse payment history and higher default risk'),
    },
    'Polish Bankruptcy': {
        'A1': ('Net profit / total assets', 'Higher profitability reduces bankruptcy risk'),
        'A2': ('Total liabilities / total assets', 'Higher leverage increases bankruptcy risk'),
        'A3': ('Working capital / total assets', 'Higher working capital indicates better liquidity and lower risk'),
        'A4': ('Current assets / short-term liabilities', 'Higher ratio indicates better short-term liquidity and lower risk'),
        'A5': ('(Cash + securities + receivables - short-term liabilities) / (operating expenses - depreciation) × 365', 'Higher ratio indicates better cash flow coverage and lower risk'),
        'A6': ('Retained earnings / total assets', 'Higher retained earnings indicate better financial stability and lower risk'),
        'A7': ('EBIT / total assets', 'Higher earnings indicate better profitability and lower risk'),
        'A8': ('Book value of equity / total liabilities', 'Higher equity relative to liabilities indicates better solvency and lower risk'),
        'A9': ('Sales / total assets', 'Higher asset turnover indicates better efficiency and lower risk'),
        'A10': ('Equity / total assets', 'Higher equity ratio indicates better financial stability and lower risk'),
        'A12': ('Gross profit / short-term liabilities', 'Higher profit relative to short-term debt indicates better ability to meet obligations'),
        'A13': ('(Gross profit + depreciation) / sales', 'Higher ratio indicates better profit margin and lower risk'),
        'A14': ('(Gross profit + interest) / total assets', 'Higher earnings relative to assets indicate better profitability and lower risk'),
        'A16': ('(Gross profit + depreciation) / total liabilities', 'Higher earnings relative to liabilities indicate better debt coverage and lower risk'),
        'A17': ('Total assets / total liabilities', 'Higher asset-to-liability ratio indicates better solvency and lower risk'),
        'A18': ('Gross profit / total assets', 'Higher gross profit margin indicates better profitability and lower risk'),
        'A19': ('Gross profit / sales', 'Higher gross margin indicates better operational efficiency and lower risk'),
        'A22': ('Profit on operating activities / total assets', 'Higher operating profit indicates better operational performance and lower risk'),
        'A23': ('Net profit / sales', 'Higher net profit margin indicates better profitability and lower risk'),
        'A24': ('Gross profit (3 years) / total assets', 'Higher cumulative profit indicates better long-term performance and lower risk'),
        'A26': ('(Net profit + depreciation) / total liabilities', 'Higher cash flow relative to liabilities indicates better debt service capacity and lower risk'),
        'A27': ('Profit on operating activities / financial expenses', 'Higher ratio indicates better ability to cover interest expenses and lower risk'),
        'A29': ('Logarithm of total assets', 'Larger firms (higher assets) tend to have lower bankruptcy risk'),
        'A30': ('(Total liabilities - cash) / sales', 'Higher ratio indicates greater leverage relative to sales and higher risk'),
        'A35': ('Profit on sales / total assets', 'Higher profit indicates better profitability and lower risk'),
        'A36': ('Total sales / total assets', 'Higher asset turnover indicates better efficiency and lower risk'),
        'A37': ('(Current assets - inventories) / long-term liabilities', 'Higher ratio indicates better ability to cover long-term obligations and lower risk'),
        'A39': ('Profit on sales / sales', 'Higher profit margin indicates better profitability and lower risk'),
        'A40': ('(Current assets - inventory - receivables) / short-term liabilities', 'Higher ratio indicates better short-term liquidity and lower risk'),
        'A42': ('Profit on operating activities / sales', 'Higher operating margin indicates better operational performance and lower risk'),
        'A46': ('(Current assets - inventory) / short-term liabilities', 'Higher quick ratio indicates better short-term liquidity and lower risk'),
        'A48': ('EBITDA / total assets', 'Higher EBITDA indicates better operational cash flow and lower risk'),
        'A49': ('EBITDA / sales', 'Higher EBITDA margin indicates better operational efficiency and lower risk'),
        'A50': ('Current assets / total liabilities', 'Higher ratio indicates better ability to cover all liabilities and lower risk'),
        'A51': ('Short-term liabilities / total assets', 'Higher ratio indicates greater short-term leverage and higher risk'),
        'A55': ('Working capital', 'Higher working capital indicates better liquidity and lower risk'),
        'A56': ('(Sales - cost of products sold) / sales', 'Higher gross margin indicates better operational efficiency and lower risk'),
        'A58': ('Total costs / total sales', 'Higher cost ratio indicates lower efficiency and higher risk'),
        'A59': ('Long-term liabilities / equity', 'Higher ratio indicates greater leverage and higher risk'),
        'A60': ('Sales / inventory', 'Higher inventory turnover indicates better efficiency and lower risk'),
        'A64': ('Sales / fixed assets', 'Higher fixed asset turnover indicates better efficiency and lower risk'),
    },
    'German Credit (Statlog)': {
        'Attribute2': ('Duration in months', 'Longer loan duration increases default risk due to extended exposure'),
        'Attribute5': ('Credit amount', 'Larger credit amounts increase default risk due to higher exposure'),
        'Attribute8': ('Installment rate (% of disposable income)', 'Higher installment burden increases default risk by reducing financial flexibility'),
        'Attribute11': ('Present residence since', 'Longer residence indicates stability and lower risk of default'),
    },
    'Give Me Some Credit': {
        'RevolvingUtilizationOfUnsecuredLines': ('Revolving utilization of unsecured lines', 'Higher utilization indicates greater financial stress and higher default risk'),
        'NumberOfTime30-59DaysPastDueNotWorse': ('30-59 days past due (not worse)', 'More payment delays indicate higher default risk'),
        'NumberOfTime60-89DaysPastDueNotWorse': ('60-89 days past due (not worse)', 'More payment delays indicate higher default risk'),
        'NumberOfTimes90DaysLate': ('90+ days late', 'More severe payment delays indicate higher default risk'),
        'DebtRatio': ('Debt ratio', 'Higher debt burden increases default risk by reducing financial flexibility'),
        'MonthlyIncome': ('Monthly income', 'Higher income provides greater repayment capacity and lower default risk'),
    },
    'Lending Club (Zenodo)': {
        'revenue': ('Annual income', 'Higher income provides greater repayment capacity and lower default risk'),
        'fico_n': ('FICO credit score', 'Higher FICO score indicates better credit history and lower default risk'),
        'dti_n': ('Debt-to-income ratio', 'Higher debt burden increases financial stress and default risk'),
    },
}

# Create table with all constrained features
all_features_data = []
for dataset in constraints_full['Dataset'].unique():
    # Get constraints for this dataset
    dataset_constraints = constraints_full[constraints_full['Dataset'] == dataset]
    
    # Get feature mapping for this dataset
    features_dict = all_constrained_features.get(dataset, {})
    
    for _, row in dataset_constraints.iterrows():
        feature = row['Feature']
        constraint = row['Constraint']
        constraint_text = 'Increasing (+1)' if constraint == 1 else 'Decreasing (-1)'
        
        # Get description and reasoning from mapping, or use defaults
        if feature in features_dict:
            description, reasoning = features_dict[feature]
        else:
            # Fallback for features not in mapping
            description = feature
            reasoning = 'Monotonicity constraint based on economic reasoning' if constraint == 1 else 'Monotonicity constraint based on economic reasoning'
        
        all_features_data.append({
            'Dataset': dataset,
            'Feature': feature,
            'Description': description,
            'Constraint': constraint_text,
            'Economic Reasoning': reasoning,
        })

table4b = pd.DataFrame(all_features_data).set_index(['Dataset', 'Feature'])

# %%
# 5. Hyperparameter grid search metadata
grid_search_metadata = [
    {
        'Dataset': 'Taiwan Credit',
        'Grid Size (XGBoost)': '5x5x5x5 = 625',
        'Grid Size (LightGBM)': '5x5x5x5 = 625',
        'Grid Size (CatBoost)': '5x5x5x5 = 625',
        'Parity Across Libraries': 'Yes (625 each)',
        'Notes': 'Standard grid search with 5 values per hyperparameter'
    },
    {
        'Dataset': 'Polish Bankruptcy',
        'Grid Size (XGBoost)': '5x5x5x5 = 625',
        'Grid Size (LightGBM)': '5x5x5x5 = 625',
        'Grid Size (CatBoost)': '5x5x5x5 = 625',
        'Parity Across Libraries': 'Yes (625 each)',
        'Notes': 'Standard grid search with 5 values per hyperparameter'
    },
    {
        'Dataset': 'German Credit (Statlog)',
        'Grid Size (XGBoost)': '5x5x5x5 = 625',
        'Grid Size (LightGBM)': '5x5x5x5 = 625',
        'Grid Size (CatBoost)': '5x5x5x5 = 625',
        'Parity Across Libraries': 'Yes (625 each)',
        'Notes': 'Standard grid search with 5 values per hyperparameter'
    },
    {
        'Dataset': 'Give Me Some Credit',
        'Grid Size (XGBoost)': '5x5x5x5 = 625',
        'Grid Size (LightGBM)': '5x5x5x5 = 625',
        'Grid Size (CatBoost)': '5x5x5x5 = 625',
        'Parity Across Libraries': 'Yes (625 each)',
        'Notes': 'Standard grid search with 5 values per hyperparameter'
    },
    {
        'Dataset': 'Lending Club (Zenodo)',
        'Grid Size (XGBoost)': '4x4x4x4 = 256',
        'Grid Size (LightGBM)': '4x4x4x4 = 256',
        'Grid Size (CatBoost)': '4x4x4x4 = 256',
        'Parity Across Libraries': 'Yes (256 each)',
        'Notes': 'Reduced grid search (4 values per hyperparameter) due to large dataset size (~1M samples)'
    },
]
table5a = pd.DataFrame(grid_search_metadata).set_index('Dataset')

# %%
# 6. Best hyperparameters (aggregated, showing only key tuned parameters)
key_hyperparams = {
    'XGBoost': ['learning_rate', 'n_estimators', 'max_depth', 'reg_lambda'],
    'LightGBM': ['learning_rate', 'n_estimators', 'num_leaves', 'min_child_samples'],
    'CatBoost': ['learning_rate', 'n_estimators', 'depth', 'l2_leaf_reg'],
}

hyperparams_data = []
for dataset_dir in dataset_dirs:
    hyperparams_path = RESULTS_DIR / dataset_dir / 'best_hyperparameters.csv'
    if hyperparams_path.exists():
        df = pd.read_csv(hyperparams_path)
        dataset_name = dataset_name_map.get(dataset_dir, dataset_dir)
        
        for _, row in df.iterrows():
            model_name = row['Model']
            # Determine library
            if 'XGBoost' in model_name:
                library = 'XGBoost'
                params = key_hyperparams['XGBoost']
            elif 'LightGBM' in model_name:
                library = 'LightGBM'
                params = key_hyperparams['LightGBM']
            elif 'CatBoost' in model_name:
                library = 'CatBoost'
                params = key_hyperparams['CatBoost']
            else:
                continue
            
            # Extract key hyperparameters
            hyperparam_row = {
                'Dataset': dataset_name,
                'Library': library,
                'Model Type': 'Unconstrained' if 'Unconstrained' in model_name else ('Constrained' if 'Constrained' in model_name else 'Wrong-sign'),
            }
            
            for param in params:
                value = row.get(param, None)
                # Handle various types
                if pd.notna(value):
                    if isinstance(value, float):
                        hyperparam_row[param] = round(value, 4) if value < 1000 else int(value)
                    else:
                        hyperparam_row[param] = value
                else:
                    hyperparam_row[param] = None
            
            hyperparams_data.append(hyperparam_row)

table5b = pd.DataFrame(hyperparams_data).set_index(['Dataset', 'Library', 'Model Type'])

# %%
# 7. Summary statistics for interpretation (library-level, dataset-level, significance)
# Read PoM results to compute summary statistics
pom_df = table2.reset_index()

# Part A: Library-level summary (across all datasets)
library_summary = []
for library in pom_df['Library'].unique():
    lib_data = pom_df[pom_df['Library'] == library]
    library_summary.append({
        'Library': library,
        'Avg AUC PoM (%)': lib_data['AUC PoM mean (%)'].mean(),
        'Std AUC PoM (%)': lib_data['AUC PoM mean (%)'].std(),
        'Min AUC PoM (%)': lib_data['AUC PoM mean (%)'].min(),
        'Max AUC PoM (%)': lib_data['AUC PoM mean (%)'].max(),
        'Avg Brier PoM (%)': lib_data['Brier PoM mean (%)'].mean(),
        'Std Brier PoM (%)': lib_data['Brier PoM mean (%)'].std(),
        'Min Brier PoM (%)': lib_data['Brier PoM mean (%)'].min(),
        'Max Brier PoM (%)': lib_data['Brier PoM mean (%)'].max(),
        'N Datasets': len(lib_data),
    })

table6a = pd.DataFrame(library_summary).set_index('Library')

# Part B: Dataset-level summary (across all libraries, excluding wrong-sign)
dataset_summary_pom = []
for dataset in pom_df['Dataset'].unique():
    dataset_data = pom_df[(pom_df['Dataset'] == dataset) & (~pom_df['Library'].str.contains('Wrong'))]
    if len(dataset_data) > 0:
        dataset_summary_pom.append({
            'Dataset': dataset,
            'Avg AUC PoM (%)': dataset_data['AUC PoM mean (%)'].mean(),
            'Std AUC PoM (%)': dataset_data['AUC PoM mean (%)'].std(),
            'Min AUC PoM (%)': dataset_data['AUC PoM mean (%)'].min(),
            'Max AUC PoM (%)': dataset_data['AUC PoM mean (%)'].max(),
            'Avg Brier PoM (%)': dataset_data['Brier PoM mean (%)'].mean(),
            'Std Brier PoM (%)': dataset_data['Brier PoM mean (%)'].std(),
            'Min Brier PoM (%)': dataset_data['Brier PoM mean (%)'].min(),
            'Max Brier PoM (%)': dataset_data['Brier PoM mean (%)'].max(),
            'N Libraries': len(dataset_data),
        })

table6b = pd.DataFrame(dataset_summary_pom).set_index('Dataset')

# Part C: Statistical significance summary
significance_summary = []
metrics = ['AUC', 'PR-AUC', 'LogLoss', 'Brier']
for metric in metrics:
    ci_col = f'{metric} CI excl 0'
    if ci_col in pom_df.columns:
        total = len(pom_df)
        significant = pom_df[ci_col].sum()
        pct_significant = (significant / total) * 100
        
        # Break down by library
        by_library = {}
        for library in pom_df['Library'].unique():
            lib_data = pom_df[pom_df['Library'] == library]
            lib_total = len(lib_data)
            lib_sig = lib_data[ci_col].sum()
            by_library[library] = f'{lib_sig}/{lib_total} ({lib_sig/lib_total*100:.1f}%)'
        
        significance_summary.append({
            'Metric': metric,
            'Significant (Total)': f'{int(significant)}/{total} ({pct_significant:.1f}%)',
            'XGBoost': by_library.get('XGBoost', 'N/A'),
            'LightGBM': by_library.get('LightGBM', 'N/A'),
            'CatBoost': by_library.get('CatBoost', 'N/A'),
            'XGBoost Wrong-sign': by_library.get('XGBoost Wrong-sign', 'N/A'),
        })

table6c = pd.DataFrame(significance_summary).set_index('Metric')

# %%
# Save all aggregated tables to Excel (preserves multi-indexing)
AGGREGATED_DIR = RESULTS_DIR / 'aggregated'
AGGREGATED_DIR.mkdir(exist_ok=True)

excel_path = AGGREGATED_DIR / 'aggregated_tables.xlsx'
with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
    table1.to_excel(writer, sheet_name='Dataset Summary', index=False)
    table2.to_excel(writer, sheet_name='PoM Results')  # Multi-index preserved
    table3.to_excel(writer, sheet_name='Raw Metrics')  # Multi-index preserved
    table4a.to_excel(writer, sheet_name='Constraints Summary')  # Part A: Summary with Dataset index
    table4b.to_excel(writer, sheet_name='Constraints All Features')  # Part B: All constrained features with multi-index
    table5a.to_excel(writer, sheet_name='Hyperparameter Grid Search')  # Grid search metadata
    table5b.to_excel(writer, sheet_name='Best Hyperparameters')  # Best hyperparameters with multi-index
    table6a.to_excel(writer, sheet_name='Summary Library-Level')  # Library averages across datasets
    table6b.to_excel(writer, sheet_name='Summary Dataset-Level')
    table6c.to_excel(writer, sheet_name='Summary Significance')  # Statistical significance summary

print(f"Saved aggregated tables to: {excel_path}")

# %%
table1
# %%
table2
# %%
table3
# %%
table4a  # Constraints summary
# %%
table4b  # Constraints examples
# %%
table5a  # Hyperparameter grid search metadata
# %%
table5b  # Best hyperparameters
# %%
