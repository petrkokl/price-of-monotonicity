import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import average_precision_score, log_loss, brier_score_loss, roc_auc_score
import pandas.api.types as pdt
from sklearn.calibration import calibration_curve
import joblib


PALETTE = {
    'ice': '#4C78A8',
    'pdp': '#F58518',
    'unconstrained': '#4C78A8',
    'constrained': '#54A24B',
    'wrong': '#E45756',
    'perfect': '#9E9E9E',
}


def set_econ_plot_style() -> None:
    """Set a clean, consistent Matplotlib style suitable for econ publications."""
    plt.rcParams.update({
        'figure.dpi': 120,
        'savefig.dpi': 300,
        'font.family': 'DejaVu Serif',
        'font.size': 12,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'axes.spines.right': False,
        'axes.spines.top': False,
        'axes.grid': True,
        'grid.color': '#D9D9D9',
        'grid.linestyle': '-',
        'grid.linewidth': 0.6,
        'legend.frameon': True,
        'legend.fancybox': True,
        'legend.framealpha': 0.9,
        'legend.facecolor': 'white',
        'legend.edgecolor': '#B0B0B0',
        'legend.borderpad': 0.4,
        'legend.fontsize': 11,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
    })


BASE_DIR = Path(__file__).resolve().parent


def _get_fig_path(subdirs: list[str], filename: str) -> Path:
    """Build figures path like figures/<subdirs...>/<filename> and ensure dirs exist."""
    target_dir = BASE_DIR / 'figures'
    for part in subdirs:
        target_dir = target_dir / part
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir / filename


def get_or_train_model(name: str,
                       base_estimator,
                       param_grid: dict,
                       X_tr,
                       y_tr,
                       models_dir: Path,
                       force_retrain: bool = False,
                       train_if_missing: bool = True):
    """Load a fitted model by name, or train via GridSearchCV and save it.

    Returns (fitted_estimator, was_trained: bool)
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / f"{name}.joblib"

    if not force_retrain and path.exists():
        try:
            loaded = joblib.load(str(path))
            return loaded, False
        except Exception:
            pass
        if not train_if_missing:
            raise RuntimeError(f"Model {name} not found at {path} and train_if_missing=False")

    grid = GridSearchCV(base_estimator, param_grid, cv=3, scoring='neg_log_loss',
                        n_jobs=-1, pre_dispatch=1, verbose=2)
    grid.fit(X_tr, y_tr)
    best = grid.best_estimator_
    try:
        joblib.dump(best, str(path))
        print(f"Saved model to {path}")
    except Exception as e:
        print(f"Warning: failed to save {path.name}: {e}")
    return best, True


def calculate_metrics(y_true, y_proba, model_name: str) -> dict:
    """Calculate comprehensive evaluation metrics."""
    metrics = {
        'Model': model_name,
        'AUC': roc_auc_score(y_true, y_proba),
        'PR-AUC': average_precision_score(y_true, y_proba),
        'LogLoss': log_loss(y_true, y_proba),
        'Brier': brier_score_loss(y_true, y_proba),
    }
    return metrics


def calculate_pom(uncon_metrics: dict, best_metrics: dict, library_name: str) -> dict:
    eps = 1e-12
    pom_auc = (uncon_metrics['AUC'] - best_metrics['AUC']) / max(eps, uncon_metrics['AUC']) * 100
    pom_pr_auc = (uncon_metrics['PR-AUC'] - best_metrics['PR-AUC']) / max(eps, uncon_metrics['PR-AUC']) * 100
    pom_logloss = (best_metrics['LogLoss'] - uncon_metrics['LogLoss']) / max(eps, uncon_metrics['LogLoss']) * 100
    unconstrained_brier = uncon_metrics['Brier']
    pom_brier = (best_metrics['Brier'] - unconstrained_brier) / max(eps, unconstrained_brier) * 100
    return {
        'Library': library_name,
        'AUC PoM (%)': pom_auc,
        'PR-AUC PoM (%)': pom_pr_auc,
        'LogLoss PoM (%)': pom_logloss,
        'Brier PoM (%)': pom_brier,
    }


def paired_bootstrap(y_true,
                     proba_uncon,
                     proba_best,
                     n_bootstrap: int = 1000,
                     random_state: int = 42,
                     return_samples: bool = False) -> dict:
    """Paired-bootstrap PoM deltas with 95% percentile CIs (in %)."""
    rng = np.random.RandomState(random_state)
    n_samples = len(y_true)

    y_true_arr = y_true.values if hasattr(y_true, 'values') else np.asarray(y_true)
    p0_full = np.asarray(proba_uncon)
    p1_full = np.asarray(proba_best)

    bootstrap_pom_auc = []
    bootstrap_pom_pr = []
    bootstrap_pom_logloss = []
    bootstrap_pom_brier = []

    eps = 1e-12

    for _ in range(n_bootstrap):
        # Ensure both classes are present for AUC/PR calculations
        while True:
            idx = rng.choice(n_samples, size=n_samples, replace=True)
            y_boot = y_true_arr[idx]
            if np.unique(y_boot).size == 2:
                break

        p0 = p0_full[idx]
        p1 = p1_full[idx]

        # Discrimination
        auc0 = roc_auc_score(y_boot, p0)
        auc1 = roc_auc_score(y_boot, p1)
        pr0 = average_precision_score(y_boot, p0)
        pr1 = average_precision_score(y_boot, p1)

        # Losses / calibration (lower is better)
        ll0 = log_loss(y_boot, p0)
        ll1 = log_loss(y_boot, p1)
        br0 = brier_score_loss(y_boot, p0)
        br1 = brier_score_loss(y_boot, p1)

        # PoM definitions (relative change vs unconstrained), in percent
        pom_auc = (auc0 - auc1) / max(eps, auc0) * 100.0
        pom_pr = (pr0 - pr1) / max(eps, pr0) * 100.0
        pom_ll = (ll1 - ll0) / max(eps, ll0) * 100.0
        pom_br = (br1 - br0) / max(eps, br0) * 100.0

        bootstrap_pom_auc.append(pom_auc)
        bootstrap_pom_pr.append(pom_pr)
        bootstrap_pom_logloss.append(pom_ll)
        bootstrap_pom_brier.append(pom_br)

    def summarize(samples):
        arr = np.asarray(samples)
        ci_low, ci_high = np.percentile(arr, [2.5, 97.5])
        sem = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
        return {'mean': float(np.mean(arr)), 'se': sem, 'ci': np.array([ci_low, ci_high])}

    result = {
        'auc': summarize(bootstrap_pom_auc),
        'pr_auc': summarize(bootstrap_pom_pr),
        'logloss': summarize(bootstrap_pom_logloss),
        'brier': summarize(bootstrap_pom_brier),
    }

    if return_samples:
        result['samples'] = {
            'auc': np.asarray(bootstrap_pom_auc),
            'pr_auc': np.asarray(bootstrap_pom_pr),
            'logloss': np.asarray(bootstrap_pom_logloss),
            'brier': np.asarray(bootstrap_pom_brier),
        }

    return result


def plot_pom_violin(bootstrap_results: dict,
                    out_path_prefix: str,
                    subdirs: list[str]) -> None:
    """Make violin plots of PoM (%) distributions for AUC and Brier."""
    set_econ_plot_style()
    libs = list(bootstrap_results.keys())
    auc_data = [np.asarray(bootstrap_results[lib]['samples']['auc']) for lib in libs]
    brier_data = [np.asarray(bootstrap_results[lib]['samples']['brier']) for lib in libs]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)

    parts1 = axes[0].violinplot(auc_data, showmeans=True, showextrema=False)
    axes[0].axhline(0.0, color=PALETTE['perfect'], linestyle='--', linewidth=1)
    axes[0].set_title('PoM AUC (%)')
    axes[0].set_xticks(range(1, len(libs) + 1))
    axes[0].set_xticklabels(libs, rotation=15)
    axes[0].set_ylabel('Relative change (%)')

    parts2 = axes[1].violinplot(brier_data, showmeans=True, showextrema=False)
    axes[1].axhline(0.0, color=PALETTE['perfect'], linestyle='--', linewidth=1)
    axes[1].set_title('PoM Brier (%)')
    axes[1].set_xticks(range(1, len(libs) + 1))
    axes[1].set_xticklabels(libs, rotation=15)
    axes[1].set_ylabel('Relative change (%)')

    out_path = _get_fig_path(subdirs, f"{out_path_prefix}_pom_violins.png")
    for parts in (parts1, parts2):
        for pc in parts['bodies']:
            pc.set_facecolor(PALETTE['unconstrained'])
            pc.set_alpha(0.4)
            pc.set_edgecolor('#4F4F4F')
            pc.set_linewidth(0.6)
    plt.savefig(str(out_path), dpi=300)
    print(f"Saved PoM violin plots to {out_path}")
    plt.close(fig)


def plot_reliability_grid(y_true,
                          panels: list[tuple[str, dict[str, np.ndarray]]],
                          out_path_prefix: str,
                          subdirs: list[str],
                          n_bins: int = 10) -> None:
    """Plot a 2x2 grid of reliability diagrams."""
    set_econ_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    axes = axes.flatten()
    try:
        fig.set_constrained_layout_pads(w_pad=0.3, h_pad=0.1, wspace=0.1, hspace=0.1)
    except Exception:
        fig.subplots_adjust(hspace=0.1, wspace=0.1)
    for ax, (title, proba_by_name) in zip(axes, panels):
        ax.plot([0, 1], [0, 1], linestyle='--', color=PALETTE['perfect'], label='Perfect')
        for name, proba in proba_by_name.items():
            prob_true, prob_pred = calibration_curve(y_true, proba, n_bins=n_bins, strategy='uniform')
            key = name.lower()
            color = PALETTE['unconstrained'] if 'unconstrained' in key else (
                PALETTE['constrained'] if 'constrained' in key else (
                    PALETTE['wrong'] if 'wrong' in key else PALETTE['unconstrained']
                )
            )
            ax.plot(prob_pred, prob_true, marker='o', linewidth=1.6, label=name, color=color)
        ax.set_xlabel('Predicted probability')
        ax.set_ylabel('Observed default rate')
        ax.set_title(title)
        ax.legend(fontsize=8)
    out_path = _get_fig_path(subdirs, f"{out_path_prefix}_reliability.png")
    plt.savefig(str(out_path), dpi=300)
    print(f"Saved reliability grid to {out_path}")
    plt.close(fig)


def plot_ice_pdp_custom(est_uncon,
                        est_cons,
                        X_df: pd.DataFrame,
                        features_to_plot: list[str],
                        model_label: str,
                        out_path_prefix: str,
                        subdirs: list[str],
                        feature_desc_map: dict[str, str] | None = None,
                        grid_resolution: int = 50,
                        num_ice: int = 200,
                        random_state: int = 42) -> None:
    """Custom ICE/PDP plots: 2 columns (Unconstrained vs Constrained), rows per feature."""
    set_econ_plot_style()
    rng = np.random.RandomState(random_state)

    feature_desc_map = feature_desc_map or {}
    n_feat = len(features_to_plot)
    fig, axes = plt.subplots(n_feat, 2, figsize=(12, 4 * n_feat), constrained_layout=True)
    if n_feat == 1:
        axes = np.array([axes])
    try:
        fig.set_constrained_layout_pads(w_pad=0.1, h_pad=0.1, wspace=0.1, hspace=0.1)
    except Exception:
        fig.subplots_adjust(hspace=0.1, wspace=0.1)

    from matplotlib.lines import Line2D
    ice_handle = Line2D([0], [0], color=PALETTE['ice'], alpha=0.5, linewidth=1.0, label='ICE (individual)')
    pdp_handle = Line2D([0], [0], color=PALETTE['pdp'], linestyle='--', linewidth=2.0, label='Average (PDP)')

    n_rows = len(X_df)
    sample_size = int(min(num_ice, n_rows))
    ice_idx = rng.choice(n_rows, size=sample_size, replace=False)

    def _grid_for_feature(series: pd.Series) -> np.ndarray:
        unique_vals = np.sort(series.dropna().unique())
        if series.dtype.kind in 'biu' or len(unique_vals) <= 20:
            if len(unique_vals) > grid_resolution:
                sel = np.linspace(0, len(unique_vals) - 1, grid_resolution).round().astype(int)
                return unique_vals[sel]
            return unique_vals
        return np.linspace(series.min(), series.max(), grid_resolution)

    def _compute_ice_and_pdp(model, feat: str, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lines = []
        for idx in ice_idx:
            base = X_df.iloc[idx:idx+1].copy()
            repeated = pd.concat([base] * len(grid), ignore_index=True)
            repeated[feat] = grid
            proba = model.predict_proba(repeated)[:, 1]
            lines.append(proba)
        lines = np.vstack(lines) if len(lines) else np.zeros((0, len(grid)))
        pdp = lines.mean(axis=0) if len(lines) else np.zeros(len(grid))
        return lines, pdp

    for i, feat in enumerate(features_to_plot):
        friendly = feature_desc_map.get(feat, feat)
        xlabel = f"{feat} — {friendly}"
        # Skip non-numeric features to avoid mixed dtypes with categorical/object
        if not (pdt.is_numeric_dtype(X_df[feat]) or pdt.is_bool_dtype(X_df[feat])):
            continue
        grid = _grid_for_feature(X_df[feat])

        ax0 = axes[i, 0]
        lines_u, pdp_u = _compute_ice_and_pdp(est_uncon, feat, grid)
        for row in lines_u:
            ax0.plot(grid, row, color=PALETTE['ice'], alpha=0.13, linewidth=0.5)
        ax0.plot(grid, pdp_u, color=PALETTE['pdp'], linestyle='--', linewidth=2.0)
        ax0.set_xlabel(xlabel)
        ax0.set_ylabel('Partial dependence')

        ax1 = axes[i, 1]
        lines_c, pdp_c = _compute_ice_and_pdp(est_cons, feat, grid)
        for row in lines_c:
            ax1.plot(grid, row, color=PALETTE['ice'], alpha=0.13, linewidth=0.5)
        ax1.plot(grid, pdp_c, color=PALETTE['pdp'], linestyle='--', linewidth=2.0)
        ax1.set_xlabel(xlabel)
        ax1.set_ylabel('Partial dependence')

    axes[0, 0].legend(handles=[ice_handle, pdp_handle], loc='upper right', frameon=True)

    out_path = _get_fig_path(subdirs, f"{out_path_prefix}_ice_pdp.png")
    plt.savefig(str(out_path), dpi=300)
    print(f"Saved ICE/PDP plots to {out_path}")
    plt.close(fig)


def batch_plot_ice_pdp(est_uncon,
                       est_cons,
                       X_df: pd.DataFrame,
                       all_features: list[str],
                       model_label: str,
                       out_path_prefix: str,
                       subdirs: list[str],
                       feature_desc_map: dict[str, str] | None = None,
                       grid_resolution: int = 50,
                       num_ice: int = 200,
                       random_state: int = 42,
                       chunk_size: int = 6) -> None:
    """Generate multiple ICE/PDP figures in batches over the feature list.

    Produces pages with up to `chunk_size` rows (features) per figure, two columns
    (Unconstrained vs Constrained), and saves numbered files with the given prefix.
    """
    feature_desc_map = feature_desc_map or {}
    # Filter to numeric/bool features only to avoid categorical/object issues with ICE grids
    valid_features = [f for f in all_features if (f in X_df.columns and (pdt.is_numeric_dtype(X_df[f]) or pdt.is_bool_dtype(X_df[f])))]
    n = len(valid_features)
    if n == 0:
        return
    pages = (n + chunk_size - 1) // chunk_size
    for page_idx in range(pages):
        start = page_idx * chunk_size
        end = min(start + chunk_size, n)
        feats = valid_features[start:end]
        suffix = f"{out_path_prefix}_p{page_idx+1:02d}"
        plot_ice_pdp_custom(
            est_uncon=est_uncon,
            est_cons=est_cons,
            X_df=X_df,
            features_to_plot=feats,
            model_label=model_label,
            out_path_prefix=suffix,
            subdirs=subdirs,
            feature_desc_map=feature_desc_map,
            grid_resolution=grid_resolution,
            num_ice=num_ice,
            random_state=random_state,
        )


def print_bootstrap_report(library_name: str, result: dict) -> None:
    """Pretty-print PoM bootstrap summary for one library.

    Displays mean ± SE and 95% CI for: AUC, PR-AUC, LogLoss, Brier (all in %).
    """
    print(f"\n{library_name} PoM bootstrap (%, mean ± SE, 95% CI):")
    metrics = [
        ("auc", "AUC"),
        ("pr_auc", "PR-AUC"),
        ("logloss", "LogLoss"),
        ("brier", "Brier"),
    ]
    for key, display in metrics:
        m = result[key]
        mean = m['mean']
        se = m['se']
        ci = m['ci']
        sig = (ci[0] > 0) or (ci[1] < 0)
        mark = " [CI≠0]" if sig else ""
        print(f"  {display:8s}: {mean:6.2f} ± {se:5.2f}  [{ci[0]:6.2f}, {ci[1]:6.2f}]{mark}")


def bootstrap_result_to_row(lib_name: str, res: dict) -> dict:
    """Convert bootstrap PoM result dict into a flat row for tabulation."""
    row = {'Library': lib_name}
    for key, col in [("auc", "AUC"), ("pr_auc", "PR-AUC"), ("logloss", "LogLoss"), ("brier", "Brier")]:
        mean = res[key]['mean']
        se = res[key]['se']
        ci_low, ci_high = res[key]['ci']
        row[f"{col} PoM mean (%)"] = mean
        row[f"{col} SE (%)"] = float(se)
        row[f"{col} CI low (%)"] = float(ci_low)
        row[f"{col} CI high (%)"] = float(ci_high)
        row[f"{col} CI excl 0"] = bool((ci_low > 0) or (ci_high < 0))
    return row


def bootstrap_summary_to_df(name: str, res: dict) -> pd.DataFrame:
    """Summarize a single library's bootstrap stats into a one-row DataFrame."""
    return pd.DataFrame([{
        'Library': name,
        'AUC_PoM_mean': res['auc']['mean'],
        'AUC_PoM_se': res['auc']['se'],
        'AUC_PoM_ci_low': res['auc']['ci'][0],
        'AUC_PoM_ci_high': res['auc']['ci'][1],
        'PR_AUC_PoM_mean': res['pr_auc']['mean'],
        'PR_AUC_PoM_se': res['pr_auc']['se'],
        'PR_AUC_PoM_ci_low': res['pr_auc']['ci'][0],
        'PR_AUC_PoM_ci_high': res['pr_auc']['ci'][1],
        'LogLoss_PoM_mean': res['logloss']['mean'],
        'LogLoss_PoM_se': res['logloss']['se'],
        'LogLoss_PoM_ci_low': res['logloss']['ci'][0],
        'LogLoss_PoM_ci_high': res['logloss']['ci'][1],
        'Brier_PoM_mean': res['brier']['mean'],
        'Brier_PoM_se': res['brier']['se'],
        'Brier_PoM_ci_low': res['brier']['ci'][0],
        'Brier_PoM_ci_high': res['brier']['ci'][1],
    }])


def samples_to_long(lib: str, res: dict) -> pd.DataFrame:
    """Convert bootstrap 'samples' arrays into a long DataFrame for plotting/analysis."""
    n = len(res['samples']['auc'])
    return pd.DataFrame({
        'Library': [lib] * n,
        'AUC_PoM': res['samples']['auc'],
        'PR_AUC_PoM': res['samples']['pr_auc'],
        'LogLoss_PoM': res['samples']['logloss'],
        'Brier_PoM': res['samples']['brier'],
    })


