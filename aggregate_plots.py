# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from pathlib import Path
from typing import Dict, List
import joblib
import pandas.api.types as pdt
from matplotlib.lines import Line2D

from monotonicity_core import set_econ_plot_style, _get_fig_path, PALETTE


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / 'results'


def _dataset_name_map() -> Dict[str, str]:
    """Pretty dataset names used across the project."""
    return {
        'taiwan': 'Taiwan Credit',
        'polish_bankruptcy': 'Polish Bankruptcy',
        'german_credit': 'German Credit (Statlog)',
        'give_me_some_credit': 'Give Me Some Credit',
        'lending_club': 'Lending Club (Zenodo)',
    }


def _library_colors() -> Dict[str, str]:
    """Consistent, colorblind-friendly palette for libraries."""
    return {
        'XGBoost': '#4C78A8',    # blue
        'LightGBM': '#54A24B',   # green
        'CatBoost': '#F58518',   # orange
        'XGBoost Wrong-sign': '#E45756',  # red
    }


def _load_auc_pom_samples(dataset_dirs: List[str]) -> pd.DataFrame:
    """Load AUC PoM bootstrap samples for all datasets and libraries.

    Returns a long DataFrame with columns: [Dataset, Library, AUC_PoM].
    """
    name_map = _dataset_name_map()
    frames: List[pd.DataFrame] = []
    for ds in dataset_dirs:
        csv_path = RESULTS_DIR / ds / 'bootstrap_samples_long.csv'
        if not csv_path.exists():
            print(f"Warning: {csv_path} not found; skipping {ds}")
            continue
        df = (
            pd.read_csv(csv_path)
            .rename(columns={'AUC_PoM': 'AUC_PoM'})
        )
        if 'Library' not in df.columns or 'AUC_PoM' not in df.columns:
            print(f"Warning: {csv_path} missing required columns; skipping {ds}")
            continue
        # Exclude wrong-sign variants for the aggregated figure
        df = df[~df['Library'].astype(str).str.contains('Wrong', case=False, na=False)]
        df.insert(0, 'Dataset', name_map.get(ds, ds))
        frames.append(df[['Dataset', 'Library', 'AUC_PoM']])
    if not frames:
        return pd.DataFrame(columns=['Dataset', 'Library', 'AUC_PoM'])
    return pd.concat(frames, ignore_index=True)


def _load_all_pom_samples(dataset_dirs: List[str],
                          include_wrong_sign: bool = False) -> pd.DataFrame:
    """Load PoM bootstrap samples for all available metrics and libraries.

    Returns a wide DataFrame with columns including: Dataset, Library, AUC_PoM,
    PR_AUC_PoM, LogLoss_PoM, Brier_PoM (subset depending on availability).
    """
    name_map = _dataset_name_map()
    frames: List[pd.DataFrame] = []
    for ds in dataset_dirs:
        csv_path = RESULTS_DIR / ds / 'bootstrap_samples_long.csv'
        if not csv_path.exists():
            print(f"Warning: {csv_path} not found; skipping {ds}")
            continue
        df = pd.read_csv(csv_path)
        if 'Library' not in df.columns:
            print(f"Warning: {csv_path} missing 'Library'; skipping {ds}")
            continue
        if not include_wrong_sign:
            df = df[~df['Library'].astype(str).str.contains('Wrong', case=False, na=False)]
        df.insert(0, 'Dataset', name_map.get(ds, ds))
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _friendly_metric_names() -> Dict[str, str]:
    """Mapping from metric column to a publication-friendly title label."""
    return {
        'AUC_PoM': 'AUC (%)',
        'PR_AUC_PoM': 'PR-AUC (%)',
        'LogLoss_PoM': 'LogLoss (%)',
        'Brier_PoM': 'Brier (%)',
    }


def plot_aggregated_auc_pom_violins() -> Path:
    """Create a grouped violin plot of AUC PoM (%) across datasets and libraries.

    - X-axis: datasets (5)
    - For each dataset: 3 violins, one per library (XGBoost, LightGBM, CatBoost)
    - Y-axis: PoM AUC in percent (relative change)
    - Saves both PNG and PDF under figures/aggregated.
    """
    set_econ_plot_style()

    dataset_dirs = ['taiwan', 'polish_bankruptcy', 'german_credit', 'give_me_some_credit', 'lending_club']
    df_long = _load_auc_pom_samples(dataset_dirs)
    if df_long.empty:
        raise RuntimeError("No bootstrap samples found to plot.")

    lib_order = ['XGBoost', 'LightGBM', 'CatBoost']
    colors = _library_colors()

    datasets = list(_dataset_name_map().values())
    # Keep only datasets we actually loaded (preserve original order)
    datasets = [d for d in datasets if d in df_long['Dataset'].unique().tolist()]

    fig, ax = plt.subplots(1, 1, figsize=(10.5, 4.2), constrained_layout=True)

    # Horizontal reference at 0% (no price)
    ax.axhline(0.0, color='#9E9E9E', linestyle='--', linewidth=1.2)

    # Positioning: three violins per dataset with small offsets
    x_positions = np.arange(len(datasets))
    width = 0.22  # half-offset for left/right placement
    offsets = {
        'XGBoost': -width,
        'LightGBM': 0.0,
        'CatBoost': width,
    }

    # Draw violins per library per dataset
    for lib in lib_order:
        lib_color = colors[lib]
        for i, ds in enumerate(datasets):
            values = df_long[(df_long['Dataset'] == ds) & (df_long['Library'] == lib)]['AUC_PoM'].to_numpy()
            if values.size == 0:
                continue
            pos = x_positions[i] + offsets[lib]
            parts = ax.violinplot([values], positions=[pos], widths=0.18, showmeans=False, showextrema=False, showmedians=False)
            for pc in parts['bodies']:
                pc.set_facecolor(lib_color)
                pc.set_alpha(0.35)
                pc.set_edgecolor('#4F4F4F')
                pc.set_linewidth(0.6)
            # Median marker
            median_val = float(np.median(values))
            ax.scatter([pos], [median_val], color=lib_color, edgecolors='white', s=24, zorder=3)

    # Axis cosmetics
    ax.set_xticks(x_positions)
    ax.set_xticklabels(datasets, rotation=15)
    ax.set_ylabel('PoM AUC (%)')
    ax.set_title('AUC (%)')
    # Integer y ticks (round percents)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))

    # Legend
    from matplotlib.patches import Patch
    legend_handles = [Patch(facecolor=colors[l], edgecolor='none', alpha=0.6, label=l) for l in lib_order]
    ax.legend(handles=legend_handles, title='Library', loc='upper right',
              frameon=True, fancybox=True, framealpha=0.9)

    # Tight y-limits with a little headroom
    y_values = df_long['AUC_PoM'].to_numpy()
    if y_values.size:
        low, high = np.percentile(y_values, [1, 99])
        margin = (high - low) * 0.3 if high > low else 1.0
        ax.set_ylim(low - margin, high + margin)

    # Save
    out_png = _get_fig_path(['aggregated'], 'aggregated_pom_auc_violins.png')
    out_pdf = _get_fig_path(['aggregated'], 'aggregated_pom_auc_violins.pdf')
    plt.savefig(str(out_png), dpi=300)
    plt.savefig(str(out_pdf))
    plt.close(fig)
    print(f"Saved aggregated PoM AUC violins to {out_png} and {out_pdf}")
    return out_png


def plot_aggregated_pom_violins_grid(metrics: List[str] | None = None,
                                     include_wrong_sign: bool = False,
                                     outfile_stem: str | None = None) -> Path:
    """Create a stacked (one-column) violin grid over multiple PoM metrics.

    Each row reproduces the aggregated grouped-violin by dataset and library for
    the corresponding metric. Saves PNG and PDF to figures/aggregated.
    """
    set_econ_plot_style()

    dataset_dirs = ['taiwan', 'polish_bankruptcy', 'german_credit', 'give_me_some_credit', 'lending_club']
    df = _load_all_pom_samples(dataset_dirs, include_wrong_sign=include_wrong_sign)
    if df.empty:
        raise RuntimeError("No bootstrap samples found to plot.")

    # Determine metrics present and order
    default_order = ['AUC_PoM', 'PR_AUC_PoM', 'LogLoss_PoM', 'Brier_PoM']
    available = [m for m in default_order if m in df.columns]
    if metrics is None:
        metrics = available
    else:
        metrics = [m for m in metrics if m in available]
    if not metrics:
        raise RuntimeError("Requested metrics not found in data.")

    lib_order = ['XGBoost', 'LightGBM', 'CatBoost']
    if include_wrong_sign:
        lib_order.append('XGBoost Wrong-sign')
    colors = _library_colors()

    datasets = list(_dataset_name_map().values())
    # Keep only datasets we actually loaded (preserve original order)
    datasets = [d for d in datasets if d in df['Dataset'].unique().tolist()]
    x_positions = np.arange(len(datasets))

    n_rows = len(metrics)
    fig, axes = plt.subplots(n_rows, 1, figsize=(10.5, 3.6 * n_rows), constrained_layout=True, sharex=True)
    if n_rows == 1:
        axes = np.array([axes])

    # Positioning offsets per library
    if len(lib_order) == 3:
        width = 0.22
        offsets = {'XGBoost': -width, 'LightGBM': 0.0, 'CatBoost': width}
        violin_width = 0.18
    else:
        # Four libraries (incl. wrong-sign)
        offsets_arr = np.linspace(-0.27, 0.27, len(lib_order))
        offsets = {lib: offsets_arr[i] for i, lib in enumerate(lib_order)}
        violin_width = 0.16

    friendly = _friendly_metric_names()

    for idx, (ax, metric) in enumerate(zip(axes, metrics)):
        # Baseline
        ax.axhline(0.0, color='#9E9E9E', linestyle='--', linewidth=1.2)
        for lib in lib_order:
            lib_color = colors.get(lib, '#4F4F4F')
            for i, ds in enumerate(datasets):
                col = metric
                values = df[(df['Dataset'] == ds) & (df['Library'] == lib)][col].to_numpy()
                if values.size == 0:
                    continue
                pos = x_positions[i] + offsets[lib]
                parts = ax.violinplot([values], positions=[pos], widths=violin_width,
                                      showmeans=False, showextrema=False, showmedians=False)
                for pc in parts['bodies']:
                    pc.set_facecolor(lib_color)
                    pc.set_alpha(0.35)
                    pc.set_edgecolor('#4F4F4F')
                    pc.set_linewidth(0.6)
                median_val = float(np.median(values))
                ax.scatter([pos], [median_val], color=lib_color, edgecolors='white', s=24, zorder=3)

        # Titles and y label
        ax.set_title(friendly.get(metric, metric.replace('_', ' ')))
        ax.set_ylabel('PoM (%)')
        # Integer y ticks (round percents)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        # Panel label (a), (b), ... at top-left
        label_char = chr(97 + idx)  # 97 -> 'a'
        ax.text(0.0, 1.02, f"({label_char})", transform=ax.transAxes, ha='left', va='bottom', fontsize=12, fontweight='bold')

    # X labels on bottom row only
    axes[-1].set_xticks(x_positions)
    axes[-1].set_xticklabels(datasets, rotation=15)

    # Legend once (top-right of top axis)
    from matplotlib.patches import Patch
    legend_handles = [Patch(facecolor=_library_colors().get(l, '#4F4F4F'), edgecolor='none', alpha=0.6, label=l)
                      for l in lib_order]
    axes[0].legend(handles=legend_handles, title='Library', loc='upper right',
                   frameon=True, fancybox=True, framealpha=0.9)

    # Y-limits per panel with headroom
    for ax, metric in zip(axes, metrics):
        vals = df[metric].to_numpy()
        if vals.size:
            low, high = np.percentile(vals, [1, 99])
            margin = (high - low) * 0.3 if high > low else 1.0
            ax.set_ylim(low - margin, high + margin)

    stem = outfile_stem or 'aggregated_pom_violin_grid'
    out_png = _get_fig_path(['aggregated'], f'{stem}.png')
    out_pdf = _get_fig_path(['aggregated'], f'{stem}.pdf')
    plt.savefig(str(out_png), dpi=300)
    plt.savefig(str(out_pdf))
    plt.close(fig)
    print(f"Saved aggregated PoM multi-metric violin grid to {out_png} and {out_pdf}")
    return out_png


def plot_aggregated_pom_violins_grid_with_wrongsign() -> Path:
    """Convenience wrapper: generate the multi-metric grid including wrong-sign entries."""
    return plot_aggregated_pom_violins_grid(include_wrong_sign=True,
                                            outfile_stem='aggregated_pom_violin_grid_with_wrongsign')


def _load_pom_results_long(dataset_dirs: List[str], include_wrong_sign: bool = False) -> pd.DataFrame:
    """Load per-dataset PoM summary stats (means and 95% CIs) for AUC and Brier.

    Returns columns: Dataset, Library,
    AUC_mean, AUC_low, AUC_high, Brier_mean, Brier_low, Brier_high
    """
    name_map = _dataset_name_map()
    frames: List[pd.DataFrame] = []
    for ds in dataset_dirs:
        path = RESULTS_DIR / ds / 'pom_results_table.csv'
        if not path.exists():
            print(f"Warning: {path} not found; skipping {ds}")
            continue
        df = pd.read_csv(path)
        # Optionally exclude wrong-sign
        if not include_wrong_sign:
            df = df[~df['Library'].astype(str).str.contains('Wrong', case=False, na=False)]
        out = pd.DataFrame({
            'Dataset': name_map.get(ds, ds),
            'Library': df['Library'],
            'AUC_mean': df['AUC PoM mean (%)'],
            'AUC_low': df['AUC CI low (%)'],
            'AUC_high': df['AUC CI high (%)'],
            'Brier_mean': df['Brier PoM mean (%)'],
            'Brier_low': df['Brier CI low (%)'],
            'Brier_high': df['Brier CI high (%)'],
        })
        frames.append(out)
    if not frames:
        return pd.DataFrame(columns=['Dataset','Library','AUC_mean','AUC_low','AUC_high','Brier_mean','Brier_low','Brier_high'])
    return pd.concat(frames, ignore_index=True)


def plot_forest_pom_auc_brier(include_wrong_sign: bool = False,
                              outfile_stem: str | None = None) -> Path:
    """Forest plots of PoM means with 95% CIs for AUC and Brier across dataset×library."""
    set_econ_plot_style()
    dataset_dirs = ['taiwan', 'polish_bankruptcy', 'german_credit', 'give_me_some_credit', 'lending_club']
    df = _load_pom_results_long(dataset_dirs, include_wrong_sign=include_wrong_sign)
    if df.empty:
        raise RuntimeError('No PoM summary to plot.')

    # Order rows by dataset then library
    lib_order = ['XGBoost', 'LightGBM', 'CatBoost']
    if include_wrong_sign:
        lib_order.append('XGBoost Wrong-sign')
    ds_order = list(_dataset_name_map().values())
    df['Dataset'] = pd.Categorical(df['Dataset'], ds_order, ordered=True)
    df['Library'] = pd.Categorical(df['Library'], lib_order, ordered=True)
    df = df.sort_values(['Dataset','Library']).reset_index(drop=True)

    # Build labels and positions
    labels = [f"{d} — {l}" for d, l in zip(df['Dataset'], df['Library'])]
    y_pos = np.arange(len(labels))
    colors = _library_colors()
    row_colors = [colors[str(l)] for l in df['Library']]

    fig, axes = plt.subplots(2, 1, figsize=(10.5, max(4.0, 0.35*len(labels)) + 1.0), constrained_layout=True, sharex=False)

    # AUC panel
    ax = axes[0]
    ax.axvline(0.0, color='#9E9E9E', linestyle='--', linewidth=1.2)
    for i in range(len(df)):
        xm = float(df.iloc[i]['AUC_mean'])
        xl = float(df.iloc[i]['AUC_low'])
        xh = float(df.iloc[i]['AUC_high'])
        c = row_colors[i]
        ax.hlines(y_pos[i], xl, xh, color=c, linewidth=1.4)
        ax.plot([xm], [y_pos[i]], marker='o', color='#2F2F2F', markersize=4)
        # caps
        ax.plot([xl, xl], [y_pos[i] - 0.07, y_pos[i] + 0.07], color=c, linewidth=1.0)
        ax.plot([xh, xh], [y_pos[i] - 0.07, y_pos[i] + 0.07], color=c, linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_title('AUC (%)')
    ax.set_xlabel('PoM (%)')

    # Brier panel
    ax = axes[1]
    ax.axvline(0.0, color='#9E9E9E', linestyle='--', linewidth=1.2)
    for i in range(len(df)):
        xm = float(df.iloc[i]['Brier_mean'])
        xl = float(df.iloc[i]['Brier_low'])
        xh = float(df.iloc[i]['Brier_high'])
        c = row_colors[i]
        ax.hlines(y_pos[i], xl, xh, color=c, linewidth=1.4)
        ax.plot([xm], [y_pos[i]], marker='o', color='#2F2F2F', markersize=4)
        ax.plot([xl, xl], [y_pos[i] - 0.07, y_pos[i] + 0.07], color=c, linewidth=1.0)
        ax.plot([xh, xh], [y_pos[i] - 0.07, y_pos[i] + 0.07], color=c, linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_title('Brier (%)')
    ax.set_xlabel('PoM (%)')

    # Panel labels
    for i, ax in enumerate(axes):
        label_char = chr(97 + i)
        ax.text(0.0, 1.02, f"({label_char})", transform=ax.transAxes, ha='left', va='bottom', fontsize=12, fontweight='bold')

    stem = outfile_stem or 'aggregated_pom_forest_auc_brier'
    out_png = _get_fig_path(['aggregated'], f'{stem}.png')
    out_pdf = _get_fig_path(['aggregated'], f'{stem}.pdf')
    plt.savefig(str(out_png), dpi=300)
    plt.savefig(str(out_pdf))
    plt.close(fig)
    print(f"Saved forest plots to {out_png} and {out_pdf}")
    return out_png


def plot_forest_pom_wrongsign_only() -> Path:
    """Stand-alone forest plot for XGBoost Wrong-sign across datasets (AUC, Brier)."""
    set_econ_plot_style()
    dataset_dirs = ['taiwan', 'polish_bankruptcy', 'german_credit', 'give_me_some_credit', 'lending_club']
    df_all = _load_pom_results_long(dataset_dirs, include_wrong_sign=True)
    if df_all.empty:
        raise RuntimeError('No PoM summary available.')
    df = df_all[df_all['Library'] == 'XGBoost Wrong-sign'].copy()
    if df.empty:
        raise RuntimeError('No wrong-sign entries found to plot.')

    ds_order = list(_dataset_name_map().values())
    df['Dataset'] = pd.Categorical(df['Dataset'], ds_order, ordered=True)
    df = df.sort_values(['Dataset']).reset_index(drop=True)

    labels = df['Dataset'].tolist()
    y_pos = np.arange(len(labels))

    fig, axes = plt.subplots(2, 1, figsize=(9.5, max(3.6, 0.34*len(labels)) + 0.6), constrained_layout=True, sharex=False)

    # AUC
    ax = axes[0]
    ax.axvline(0.0, color='#9E9E9E', linestyle='--', linewidth=1.2)
    for i in range(len(df)):
        xm = float(df.iloc[i]['AUC_mean']); xl = float(df.iloc[i]['AUC_low']); xh = float(df.iloc[i]['AUC_high'])
        ax.hlines(y_pos[i], xl, xh, color='#E45756', linewidth=1.4)
        ax.plot([xm], [y_pos[i]], marker='o', color='#2F2F2F', markersize=4)
        ax.plot([xl, xl], [y_pos[i]-0.07, y_pos[i]+0.07], color='#E45756', linewidth=1.0)
        ax.plot([xh, xh], [y_pos[i]-0.07, y_pos[i]+0.07], color='#E45756', linewidth=1.0)
    ax.set_yticks(y_pos); ax.set_yticklabels(labels)
    ax.invert_yaxis()  # show datasets in scripts order top-to-bottom
    ax.set_title('Wrong-sign — AUC (%)'); ax.set_xlabel('PoM (%)')

    # Brier
    ax = axes[1]
    ax.axvline(0.0, color='#9E9E9E', linestyle='--', linewidth=1.2)
    for i in range(len(df)):
        xm = float(df.iloc[i]['Brier_mean']); xl = float(df.iloc[i]['Brier_low']); xh = float(df.iloc[i]['Brier_high'])
        ax.hlines(y_pos[i], xl, xh, color='#E45756', linewidth=1.4)
        ax.plot([xm], [y_pos[i]], marker='o', color='#2F2F2F', markersize=4)
        ax.plot([xl, xl], [y_pos[i]-0.07, y_pos[i]+0.07], color='#E45756', linewidth=1.0)
        ax.plot([xh, xh], [y_pos[i]-0.07, y_pos[i]+0.07], color='#E45756', linewidth=1.0)
    ax.set_yticks(y_pos); ax.set_yticklabels(labels)
    ax.invert_yaxis()  # show datasets in scripts order top-to-bottom
    ax.set_title('Wrong-sign — Brier (%)'); ax.set_xlabel('PoM (%)')

    # Panel labels
    for i, ax in enumerate(axes):
        label_char = chr(97 + i)
        ax.text(0.0, 1.02, f"({label_char})", transform=ax.transAxes, ha='left', va='bottom', fontsize=12, fontweight='bold')

    out_png = _get_fig_path(['aggregated'], 'wrongsign_pom_forest_auc_brier.png')
    out_pdf = _get_fig_path(['aggregated'], 'wrongsign_pom_forest_auc_brier.pdf')
    plt.savefig(str(out_png), dpi=300); plt.savefig(str(out_pdf)); plt.close(fig)
    print(f"Saved wrong-sign forest plots to {out_png} and {out_pdf}")
    return out_png


def plot_dumbbell_xgb_uncon_to_wrongsign() -> Path:
    """Stand-alone dumbbell: XGBoost Unconstrained → Wrong-sign (AUC, Brier)."""
    set_econ_plot_style()
    dataset_dirs = ['taiwan', 'polish_bankruptcy', 'german_credit', 'give_me_some_credit', 'lending_club']
    name_map = _dataset_name_map()
    rows = []
    for ds in dataset_dirs:
        path = RESULTS_DIR / ds / 'raw_metrics_comparison.csv'
        if not path.exists():
            continue
        df = pd.read_csv(path)
        u = df[df['Model'] == 'XGBoost Unconstrained']
        w = df[df['Model'] == 'XGBoost Wrong-sign']
        if len(u) and len(w):
            u = u.iloc[0]; w = w.iloc[0]
            rows.append({'Dataset': name_map.get(ds, ds),
                         'AUC_u': float(u['AUC']), 'AUC_w': float(w['AUC']),
                         'Brier_u': float(u['Brier']), 'Brier_w': float(w['Brier'])})
    if not rows:
        raise RuntimeError('No XGBoost Unconstrained/Wrong-sign pairs found.')

    labels = [r['Dataset'] for r in rows]; y_pos = np.arange(len(rows))
    fig, axes = plt.subplots(2, 1, figsize=(9.5, max(3.6, 0.34*len(rows)) + 0.6), constrained_layout=True, sharex=False)

    # AUC
    ax = axes[0]
    for i, r in enumerate(rows):
        ax.plot([r['AUC_u'], r['AUC_w']], [i, i], color='#E45756', linewidth=2.0, alpha=0.9)
        ax.scatter([r['AUC_u'], r['AUC_w']], [i, i], color=['#4F4F4F', '#E45756'], s=28, zorder=3)
    ax.set_yticks(y_pos); ax.set_yticklabels(labels)
    ax.set_title('XGBoost: Unconstrained → Wrong-sign — AUC (level)'); ax.set_xlabel('AUC')

    # Brier
    ax = axes[1]
    for i, r in enumerate(rows):
        ax.plot([r['Brier_u'], r['Brier_w']], [i, i], color='#E45756', linewidth=2.0, alpha=0.9)
        ax.scatter([r['Brier_u'], r['Brier_w']], [i, i], color=['#4F4F4F', '#E45756'], s=28, zorder=3)
    ax.set_yticks(y_pos); ax.set_yticklabels(labels)
    ax.set_title('XGBoost: Unconstrained → Wrong-sign — Brier (level)'); ax.set_xlabel('Brier score')

    for i, ax in enumerate(axes):
        label_char = chr(97 + i)
        ax.text(0.0, 1.02, f"({label_char})", transform=ax.transAxes, ha='left', va='bottom', fontsize=12, fontweight='bold')

    out_png = _get_fig_path(['aggregated'], 'wrongsign_dumbbell_xgb_u_to_w.png')
    out_pdf = _get_fig_path(['aggregated'], 'wrongsign_dumbbell_xgb_u_to_w.pdf')
    plt.savefig(str(out_png), dpi=300); plt.savefig(str(out_pdf)); plt.close(fig)
    print(f"Saved wrong-sign dumbbells (U→W) to {out_png} and {out_pdf}")
    return out_png


def plot_wrongsign_pom_violin_grid(metrics: List[str] | None = None) -> Path:
    """Stand-alone multi-metric violin grid comparing XGBoost Constrained vs Wrong-sign.

    Rows: metrics (AUC_PoM, PR_AUC_PoM, LogLoss_PoM, Brier_PoM)
    X-axis: datasets; two violins per dataset: Constrained (XGBoost) vs Wrong-sign.
    """
    set_econ_plot_style()

    dataset_dirs = ['taiwan', 'polish_bankruptcy', 'german_credit', 'give_me_some_credit', 'lending_club']
    df_all = _load_all_pom_samples(dataset_dirs, include_wrong_sign=True)
    if df_all.empty:
        raise RuntimeError("No bootstrap samples found to plot.")

    df_ws = df_all[df_all['Library'] == 'XGBoost Wrong-sign'].copy()
    df_c = df_all[df_all['Library'] == 'XGBoost'].copy()
    if df_ws.empty or df_c.empty:
        raise RuntimeError("Missing wrong-sign or constrained bootstrap samples for XGBoost.")

    default_order = ['AUC_PoM', 'PR_AUC_PoM', 'LogLoss_PoM', 'Brier_PoM']
    available = [m for m in default_order if (m in df_ws.columns and m in df_c.columns)]
    if metrics is None:
        metrics = available
    else:
        metrics = [m for m in metrics if m in available]
    if not metrics:
        raise RuntimeError("Requested metrics not found in wrong-sign data.")

    datasets = list(_dataset_name_map().values())
    datasets = [d for d in datasets if (d in df_ws['Dataset'].unique().tolist() and d in df_c['Dataset'].unique().tolist())]
    x_positions = np.arange(len(datasets))

    friendly = _friendly_metric_names()
    n_rows = len(metrics)
    fig, axes = plt.subplots(n_rows, 1, figsize=(10.5, 3.6 * n_rows), constrained_layout=True, sharex=True)
    if n_rows == 1:
        axes = np.array([axes])

    for idx, (ax, metric) in enumerate(zip(axes, metrics)):
        ax.axhline(0.0, color='#9E9E9E', linestyle='--', linewidth=1.2)
        for i, ds in enumerate(datasets):
            # Constrained (XGBoost)
            vals_c = df_c[(df_c['Dataset'] == ds)][metric].to_numpy()
            if vals_c.size:
                parts_c = ax.violinplot([vals_c], positions=[x_positions[i] - 0.15], widths=0.25,
                                        showmeans=False, showextrema=False, showmedians=False)
                for pc in parts_c['bodies']:
                    pc.set_facecolor('#4C78A8')
                    pc.set_alpha(0.35)
                    pc.set_edgecolor('#4F4F4F')
                    pc.set_linewidth(0.6)
                med_c = float(np.median(vals_c))
                ax.scatter([x_positions[i] - 0.15], [med_c], color='#4C78A8', edgecolors='white', s=22, zorder=3)

            vals_w = df_ws[(df_ws['Dataset'] == ds)][metric].to_numpy()
            if vals_w.size:
                parts_w = ax.violinplot([vals_w], positions=[x_positions[i] + 0.15], widths=0.25,
                                        showmeans=False, showextrema=False, showmedians=False)
                for pc in parts_w['bodies']:
                    pc.set_facecolor('#E45756')
                    pc.set_alpha(0.35)
                    pc.set_edgecolor('#4F4F4F')
                    pc.set_linewidth(0.6)
                med_w = float(np.median(vals_w))
                ax.scatter([x_positions[i] + 0.15], [med_w], color='#E45756', edgecolors='white', s=22, zorder=3)

        ax.set_title(friendly.get(metric, metric.replace('_', ' ')))
        ax.set_ylabel('PoM (%)')
        # Integer percent ticks
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        # Panel label
        label_char = chr(97 + idx)
        ax.text(0.0, 1.02, f"({label_char})", transform=ax.transAxes, ha='left', va='bottom', fontsize=12, fontweight='bold')

    axes[-1].set_xticks(x_positions)
    axes[-1].set_xticklabels(datasets, rotation=15)

    # Legend (match basic violin style)
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor='#4C78A8', edgecolor='none', alpha=0.6, label='XGBoost Constrained'),
        Patch(facecolor='#E45756', edgecolor='none', alpha=0.6, label='XGBoost Wrong-sign'),
    ]
    axes[0].legend(handles=legend_handles, title='Model', loc='upper right',
                   frameon=True, fancybox=True, framealpha=0.9)

    out_png = _get_fig_path(['aggregated'], 'wrongsign_vs_constrained_pom_violin_grid.png')
    out_pdf = _get_fig_path(['aggregated'], 'wrongsign_vs_constrained_pom_violin_grid.pdf')
    plt.savefig(str(out_png), dpi=300)
    plt.savefig(str(out_pdf))
    plt.close(fig)
    print(f"Saved wrong-sign vs constrained violin grid to {out_png} and {out_pdf}")
    return out_png
def _load_raw_metrics_long(dataset_dirs: List[str]) -> pd.DataFrame:
    """Load absolute metrics for unconstrained vs constrained models (exclude wrong-sign)."""
    name_map = _dataset_name_map()
    rows = []
    for ds in dataset_dirs:
        path = RESULTS_DIR / ds / 'raw_metrics_comparison.csv'
        if not path.exists():
            print(f"Warning: {path} not found; skipping {ds}")
            continue
        df = pd.read_csv(path)
        for _, r in df.iterrows():
            model = str(r['Model'])
            if 'Wrong' in model:
                continue
            if 'Unconstrained' in model:
                lib = model.split()[0]
                rows.append({'Dataset': name_map.get(ds, ds), 'Library': lib, 'Type': 'Unconstrained',
                             'AUC': r.get('AUC', np.nan), 'Brier': r.get('Brier', np.nan)})
            elif 'Constrained' in model:
                lib = model.split()[0]
                rows.append({'Dataset': name_map.get(ds, ds), 'Library': lib, 'Type': 'Constrained',
                             'AUC': r.get('AUC', np.nan), 'Brier': r.get('Brier', np.nan)})
    return pd.DataFrame(rows)


def plot_dumbbell_uncon_vs_con() -> Path:
    """Dumbbell plots (AUC, Brier) connecting Unconstrained to Constrained per dataset×library."""
    set_econ_plot_style()
    dataset_dirs = ['taiwan', 'polish_bankruptcy', 'german_credit', 'give_me_some_credit', 'lending_club']
    df = _load_raw_metrics_long(dataset_dirs)
    if df.empty:
        raise RuntimeError('No raw metrics to plot dumbbells.')

    lib_order = ['XGBoost', 'LightGBM', 'CatBoost']
    ds_order = list(_dataset_name_map().values())
    colors = _library_colors()

    # Prepare pairs
    pairs = []
    for ds in ds_order:
        for lib in lib_order:
            sub = df[(df['Dataset'] == ds) & (df['Library'] == lib)]
            if {'Unconstrained','Constrained'}.issubset(set(sub['Type'])):
                u = sub[sub['Type']=='Unconstrained'].iloc[0]
                c = sub[sub['Type']=='Constrained'].iloc[0]
                pairs.append({
                    'label': f"{ds} — {lib}",
                    'lib': lib,
                    'AUC_u': float(u['AUC']), 'AUC_c': float(c['AUC']),
                    'Brier_u': float(u['Brier']), 'Brier_c': float(c['Brier']),
                })
    if not pairs:
        raise RuntimeError('No unconstrained/constrained pairs found.')

    labels = [p['label'] for p in pairs]
    y_pos = np.arange(len(pairs))
    row_colors = [colors[p['lib']] for p in pairs]

    fig, axes = plt.subplots(2, 1, figsize=(10.5, max(4.0, 0.35*len(pairs)) + 1.0), constrained_layout=True, sharex=False)

    # AUC dumbbells
    ax = axes[0]
    for i, p in enumerate(pairs):
        ax.plot([p['AUC_u'], p['AUC_c']], [i, i], color=row_colors[i], linewidth=2.0, alpha=0.9)
        ax.scatter([p['AUC_u'], p['AUC_c']], [i, i], color=['#4F4F4F', row_colors[i]], s=28, zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_title('AUC (level)')
    ax.set_xlabel('AUC')

    # Brier dumbbells (lower is better)
    ax = axes[1]
    for i, p in enumerate(pairs):
        ax.plot([p['Brier_u'], p['Brier_c']], [i, i], color=row_colors[i], linewidth=2.0, alpha=0.9)
        ax.scatter([p['Brier_u'], p['Brier_c']], [i, i], color=['#4F4F4F', row_colors[i]], s=28, zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_title('Brier (level)')
    ax.set_xlabel('Brier score')

    # Panel labels
    for i, ax in enumerate(axes):
        label_char = chr(97 + i)
        ax.text(0.0, 1.02, f"({label_char})", transform=ax.transAxes, ha='left', va='bottom', fontsize=12, fontweight='bold')

    out_png = _get_fig_path(['aggregated'], 'aggregated_dumbbell_auc_brier.png')
    out_pdf = _get_fig_path(['aggregated'], 'aggregated_dumbbell_auc_brier.pdf')
    plt.savefig(str(out_png), dpi=300)
    plt.savefig(str(out_pdf))
    plt.close(fig)
    print(f"Saved dumbbell plots to {out_png} and {out_pdf}")
    return out_png


def plot_dumbbell_xgb_with_wrongsign() -> Path:
    """Dumbbell for XGBoost only: connect Unconstrained→Constrained (green) and Unconstrained→Wrong-sign (red).

    Two panels: AUC (level), Brier (level).
    """
    set_econ_plot_style()
    dataset_dirs = ['taiwan', 'polish_bankruptcy', 'german_credit', 'give_me_some_credit', 'lending_club']
    name_map = _dataset_name_map()

    # Load raw metrics, but keep wrong-sign just for XGBoost
    rows = []
    for ds in dataset_dirs:
        path = RESULTS_DIR / ds / 'raw_metrics_comparison.csv'
        if not path.exists():
            continue
        df = pd.read_csv(path)
        ds_name = name_map.get(ds, ds)
        # Extract XGBoost rows
        xgb_u = df[df['Model'] == 'XGBoost Unconstrained']
        xgb_c = df[df['Model'] == 'XGBoost Constrained']
        xgb_w = df[df['Model'] == 'XGBoost Wrong-sign']
        if len(xgb_u) and len(xgb_c) and len(xgb_w):
            u = xgb_u.iloc[0]
            c = xgb_c.iloc[0]
            w = xgb_w.iloc[0]
            rows.append({
                'Dataset': ds_name,
                'AUC_u': float(u['AUC']), 'AUC_c': float(c['AUC']), 'AUC_w': float(w['AUC']),
                'Brier_u': float(u['Brier']), 'Brier_c': float(c['Brier']), 'Brier_w': float(w['Brier']),
            })
    if not rows:
        raise RuntimeError('No XGBoost triplets found for dumbbell with wrong-sign.')

    pairs = rows
    labels = [p['Dataset'] for p in pairs]
    y_pos = np.arange(len(pairs))

    fig, axes = plt.subplots(2, 1, figsize=(10.5, max(4.0, 0.35*len(pairs)) + 1.0), constrained_layout=True, sharex=False)

    # AUC panel
    ax = axes[0]
    for i, p in enumerate(pairs):
        # U→C (green)
        ax.plot([p['AUC_u'], p['AUC_c']], [i, i], color='#54A24B', linewidth=2.0, alpha=0.9)
        ax.scatter([p['AUC_u'], p['AUC_c']], [i, i], color=['#4F4F4F', '#54A24B'], s=28, zorder=3)
        # U→W (red)
        ax.plot([p['AUC_u'], p['AUC_w']], [i, i], color='#E45756', linewidth=2.0, alpha=0.9)
        ax.scatter([p['AUC_u'], p['AUC_w']], [i, i], color=['#4F4F4F', '#E45756'], s=28, zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_title('XGBoost — AUC (level)')
    ax.set_xlabel('AUC')

    # Brier panel
    ax = axes[1]
    for i, p in enumerate(pairs):
        ax.plot([p['Brier_u'], p['Brier_c']], [i, i], color='#54A24B', linewidth=2.0, alpha=0.9)
        ax.scatter([p['Brier_u'], p['Brier_c']], [i, i], color=['#4F4F4F', '#54A24B'], s=28, zorder=3)
        ax.plot([p['Brier_u'], p['Brier_w']], [i, i], color='#E45756', linewidth=2.0, alpha=0.9)
        ax.scatter([p['Brier_u'], p['Brier_w']], [i, i], color=['#4F4F4F', '#E45756'], s=28, zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_title('XGBoost — Brier (level)')
    ax.set_xlabel('Brier score')

    # Panel labels
    for i, ax in enumerate(axes):
        label_char = chr(97 + i)
        ax.text(0.0, 1.02, f"({label_char})", transform=ax.transAxes, ha='left', va='bottom', fontsize=12, fontweight='bold')

    out_png = _get_fig_path(['aggregated'], 'aggregated_dumbbell_xgb_wrongsign.png')
    out_pdf = _get_fig_path(['aggregated'], 'aggregated_dumbbell_xgb_wrongsign.pdf')
    plt.savefig(str(out_png), dpi=300)
    plt.savefig(str(out_pdf))
    plt.close(fig)
    print(f"Saved XGBoost wrong-sign dumbbells to {out_png} and {out_pdf}")
    return out_png


def plot_constraints_coverage() -> Path:
    """Stacked bar: counts of +1 (increasing) and −1 (decreasing) constraints per dataset."""
    set_econ_plot_style()
    dataset_dirs = ['taiwan', 'polish_bankruptcy', 'german_credit', 'give_me_some_credit', 'lending_club']
    name_map = _dataset_name_map()
    rows = []
    for ds in dataset_dirs:
        path = RESULTS_DIR / ds / 'monotone_constraints_spec.csv'
        if not path.exists():
            print(f"Warning: {path} not found; skipping {ds}")
            continue
        df = pd.read_csv(path)
        inc = int((df['Constraint'] == 1).sum())
        dec = int((df['Constraint'] == -1).sum())
        rows.append({'Dataset': name_map.get(ds, ds), 'Increasing': inc, 'Decreasing': dec})
    cov = pd.DataFrame(rows)
    if cov.empty:
        raise RuntimeError('No constraints specs to plot.')

    cov = cov.set_index('Dataset').loc[list(name_map.values())]
    x = np.arange(len(cov.index))
    fig, ax = plt.subplots(1, 1, figsize=(10.5, 3.8), constrained_layout=True)
    ax.bar(x, cov['Increasing'], color='#E45756', label='Increasing (+1)')
    ax.bar(x, cov['Decreasing'], bottom=cov['Increasing'], color='#54A24B', label='Decreasing (-1)')
    ax.set_xticks(x)
    ax.set_xticklabels(cov.index, rotation=15)
    ax.set_ylabel('Number of constrained features')
    ax.set_title('Monotonicity constraints coverage')
    ax.legend(loc='upper right', frameon=True, fancybox=True, framealpha=0.9)

    out_png = _get_fig_path(['aggregated'], 'aggregated_constraints_coverage.png')
    out_pdf = _get_fig_path(['aggregated'], 'aggregated_constraints_coverage.pdf')
    plt.savefig(str(out_png), dpi=300)
    plt.savefig(str(out_pdf))
    plt.close(fig)
    print(f"Saved constraints coverage bars to {out_png} and {out_pdf}")
    return out_png


def plot_calibration_slope_intercept_summary() -> None:
    """Placeholder: requires per-dataset saved calibration slope/intercept.

    If files `calibration_summary.csv` exist under each results/<dataset>/, they will be
    read and a summary dot plot will be produced. Otherwise, prints a guidance message.
    """
    dataset_dirs = ['taiwan', 'polish_bankruptcy', 'german_credit', 'give_me_some_credit', 'lending_club']
    found = False
    frames = []
    for ds in dataset_dirs:
        path = RESULTS_DIR / ds / 'calibration_summary.csv'
        if path.exists():
            frames.append(pd.read_csv(path))
            found = True
    if not found:
        print('Calibration slope/intercept summaries not found. To include this figure, persist calibration summaries per dataset and rerun plotting.')
        return
    # If implemented in future: merge and plot here.


def plot_selected_ice_pdp_grid() -> Path:
    """Create a 2x2 ICE/PDP grid for selected dataset-feature pairs.

    Layout:
    - Row 1: Taiwan Credit — feature X6 (repayment status; higher = more delay)
    - Row 2: Lending Club — feature fico_n (FICO; higher = safer)
    - Columns: Unconstrained (left) vs Constrained (right), XGBoost models.

    Saves PNG and PDF to figures/aggregated and returns PNG path.
    """
    set_econ_plot_style()

    models_base = BASE_DIR / 'models'
    tai_u = joblib.load(str(models_base / 'taiwan' / 'xgb_uncon.joblib'))
    tai_c = joblib.load(str(models_base / 'taiwan' / 'xgb_best.joblib'))
    lc_u = joblib.load(str(models_base / 'lending_club' / 'xgb_uncon.joblib'))
    lc_c = joblib.load(str(models_base / 'lending_club' / 'xgb_best.joblib'))

    # Taiwan: use ucimlrepo fetch (as in 01-pk-taiwan.py)
    from ucimlrepo import fetch_ucirepo
    tai_X = fetch_ucirepo(id=350).data.features

    # Lending Club: read curated CSV (as in 05-pk-lending_club.py)
    lc_df = (
        pd.read_csv(str(BASE_DIR / 'data' / 'lending_club' / 'LC_loans_granting_model_dataset.csv'), dtype={
            'id': 'str', 'issue_d': 'str', 'revenue': 'float', 'dti_n': 'float',
            'loan_amnt': 'float', 'fico_n': 'float', 'emp_length': 'str',
            'purpose': 'str', 'home_ownership_n': 'str', 'desc': 'str'
        })
        .assign(
            issue_d=lambda df_: pd.to_datetime(df_['issue_d'].str.replace(r'(\d{2})$', r'20\\1'),
                                               errors='raise', format='%b-%Y'),
            issue_year=lambda df_: df_['issue_d'].dt.year
        )
        [[
            'issue_d', 'issue_year', 'revenue', 'dti_n', 'loan_amnt', 'fico_n',
            'emp_length', 'purpose', 'home_ownership_n', 'addr_state', 'Default'
        ]]
    )
    lc_features = ['revenue', 'dti_n', 'loan_amnt', 'fico_n', 'emp_length', 'purpose', 'home_ownership_n', 'addr_state']
    lc_X = lc_df[lc_features].astype({c: 'category' for c in ['emp_length', 'purpose', 'home_ownership_n', 'addr_state']})

    def _grid_for_feature(series: pd.Series, grid_resolution: int = 60) -> np.ndarray:
        unique_vals = np.sort(series.dropna().unique())
        if series.dtype.kind in 'biu' or len(unique_vals) <= 20:
            if len(unique_vals) > grid_resolution:
                sel = np.linspace(0, len(unique_vals) - 1, grid_resolution).round().astype(int)
                return unique_vals[sel]
        return np.linspace(series.min(), series.max(), grid_resolution)

    rng = np.random.RandomState(42)
    def _ice_pdp(model, X_df: pd.DataFrame, feature: str, grid: np.ndarray, num_ice: int = 300) -> tuple[np.ndarray, np.ndarray]:
        n_rows = len(X_df)
        sample_size = int(min(num_ice, n_rows))
        ice_idx = rng.choice(n_rows, size=sample_size, replace=False)
        lines = []
        for idx in ice_idx:
            base = X_df.iloc[idx:idx+1].copy()
            repeated = pd.concat([base] * len(grid), ignore_index=True)
            repeated[feature] = grid
            proba = model.predict_proba(repeated)[:, 1]
            lines.append(proba)
        lines = np.vstack(lines) if len(lines) else np.zeros((0, len(grid)))
        pdp_vals = lines.mean(axis=0) if len(lines) else np.zeros(len(grid))
        return lines, pdp_vals

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0), constrained_layout=True)
    try:
        fig.set_constrained_layout_pads(w_pad=0.1, h_pad=0.1, wspace=0.1, hspace=0.1)
    except Exception:
        fig.subplots_adjust(hspace=0.1, wspace=0.1)

    # Legend handles
    ice_handle = Line2D([0], [0], color=PALETTE['ice'], alpha=0.5, linewidth=1.0, label='ICE (individual)')
    pdp_handle = Line2D([0], [0], color=PALETTE['pdp'], linestyle='--', linewidth=2.0, label='Average (PDP)')

    feat_tai = 'X6'
    if pdt.is_numeric_dtype(tai_X[feat_tai]) or pdt.is_bool_dtype(tai_X[feat_tai]):
        grid_tai = _grid_for_feature(tai_X[feat_tai])
        # Unconstrained
        lines_u, pdp_u = _ice_pdp(tai_u, tai_X, feat_tai, grid_tai)
        for row in lines_u:
            axes[0, 0].plot(grid_tai, row, color=PALETTE['ice'], alpha=0.13, linewidth=0.5)
        axes[0, 0].plot(grid_tai, pdp_u, color=PALETTE['pdp'], linestyle='--', linewidth=2.0)
        axes[0, 0].set_title('Unconstrained')
        axes[0, 0].set_ylabel('Partial dependence')
        axes[0, 0].set_xlabel('X6 — Repayment status (higher = more delay)')
        # Constrained
        lines_c, pdp_c = _ice_pdp(tai_c, tai_X, feat_tai, grid_tai)
        for row in lines_c:
            axes[0, 1].plot(grid_tai, row, color=PALETTE['ice'], alpha=0.13, linewidth=0.5)
        axes[0, 1].plot(grid_tai, pdp_c, color=PALETTE['pdp'], linestyle='--', linewidth=2.0)
        axes[0, 1].set_title('Constrained')
        axes[0, 1].set_ylabel('Partial dependence')
        axes[0, 1].set_xlabel('X6 — Repayment status (higher = more delay)')

    feat_lc = 'fico_n'
    if pdt.is_numeric_dtype(lc_X[feat_lc]) or pdt.is_bool_dtype(lc_X[feat_lc]):
        grid_lc = _grid_for_feature(lc_X[feat_lc])
        # Unconstrained
        lines_u, pdp_u = _ice_pdp(lc_u, lc_X, feat_lc, grid_lc)
        for row in lines_u:
            axes[1, 0].plot(grid_lc, row, color=PALETTE['ice'], alpha=0.13, linewidth=0.5)
        axes[1, 0].plot(grid_lc, pdp_u, color=PALETTE['pdp'], linestyle='--', linewidth=2.0)
        axes[1, 0].set_title('Unconstrained')
        axes[1, 0].set_ylabel('Partial dependence')
        axes[1, 0].set_xlabel('fico_n — FICO score (higher = safer)')
        # Constrained
        lines_c, pdp_c = _ice_pdp(lc_c, lc_X, feat_lc, grid_lc)
        for row in lines_c:
            axes[1, 1].plot(grid_lc, row, color=PALETTE['ice'], alpha=0.13, linewidth=0.5)
        axes[1, 1].plot(grid_lc, pdp_c, color=PALETTE['pdp'], linestyle='--', linewidth=2.0)
        axes[1, 1].set_title('Constrained')
        axes[1, 1].set_ylabel('Partial dependence')
        axes[1, 1].set_xlabel('fico_n — FICO score (higher = safer)')

    # Panel letters on left column: (a) Taiwan row, (b) Lending Club row
    axes[0, 0].text(0.0, 1.02, '(a)', transform=axes[0, 0].transAxes, ha='left', va='bottom', fontsize=12, fontweight='bold')
    axes[1, 0].text(0.0, 1.02, '(b)', transform=axes[1, 0].transAxes, ha='left', va='bottom', fontsize=12, fontweight='bold')

    # Legend (upper right) consistent with other violin plots
    axes[0, 1].legend(handles=[ice_handle, pdp_handle], loc='upper right', frameon=True)

    # Save
    out_png = _get_fig_path(['aggregated'], 'selected_ice_pdp.png')
    out_pdf = _get_fig_path(['aggregated'], 'selected_ice_pdp.pdf')
    plt.savefig(str(out_png), dpi=300)
    plt.savefig(str(out_pdf))
    plt.close(fig)
    print(f"Saved selected ICE/PDP grid to {out_png} and {out_pdf}")
    return out_png

if __name__ == '__main__':
    plot_aggregated_auc_pom_violins()
    plot_aggregated_pom_violins_grid()
    plot_forest_pom_auc_brier()
    plot_dumbbell_uncon_vs_con()
    plot_constraints_coverage()
    plot_calibration_slope_intercept_summary()
    # Selected ICE/PDP grid (2x2): Taiwan X6 and Lending Club FICO
    plot_selected_ice_pdp_grid()
    plot_forest_pom_wrongsign_only()
    plot_dumbbell_xgb_uncon_to_wrongsign()
    plot_wrongsign_pom_violin_grid()
# %%
