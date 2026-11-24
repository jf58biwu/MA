
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path
from typing import Dict, Optional, Tuple, List

from utils import rebucket, extract_year

"""
Multi-keyword Rolling Metric Plots
====================================
Shared plotting utilities for PRT, JSD, and APD continuous rolling
window results. Supports plotting multiple keywords as lines in a
single plot, with optional bootstrap confidence bands.

Replaces the individual _plot_continuous() functions in:
    prt_continuous.py
    jsd_apd_continuous.py

Usage:
    Each of prt_rolling_continuous(), jsd_rolling_continuous(), and
    apd_rolling_continuous() returns a DataFrame per keyword. Collect
    these into a dict and pass to plot_rolling_metric().

    # Single keyword (replaces old per-function plot call)
    plot_rolling_metric(
        results={"fever": prt_df},
        metric="prt",
        target_word=None,
        ...
    )

    # Multiple keywords in one plot
    plot_rolling_metric(
        results={"fever": prt_df_fever, "ague": prt_df_ague},
        metric="prt",
        ...
    )

Metric-specific conventions:
    PRT:  x = midpoint between center_from and center_to (between-window)
    JSD:  x = midpoint between center_from and center_to (between-window)
    APD:  x = center directly (within-window measure)

Value columns expected per metric:
    bootstrap=False: "prt" / "jsd" / "apd"
    bootstrap=True:  "mean_prt" / "mean_jsd" / "mean_apd"
                     plus "ci_low", "ci_high", "n_samples"
"""




# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_COLORS = [
    "#2c7bb6", "#d7191c", "#1a9641", "#ff7f00",
    "#984ea3", "#a65628", "#f781bf", "#555555",
]

# Metric metadata: value column name, y axis label, x axis convention
_METRIC_CONFIG = {
    "prt": {
        "col_simple":   "prt",
        "col_bootstrap": "mean_prt",
        "ylabel":       "PRT (1 − cosine similarity)",
        "title_label":  "Prototype Distance (PRT)",
        "x_mode":       "midpoint",  # x = midpoint between center_from/center_to
    },
    "jsd": {
        "col_simple":   "jsd",
        "col_bootstrap": "mean_jsd",
        "ylabel":       "JSD (base 2)",
        "title_label":  "Jensen-Shannon Divergence (JSD)",
        "x_mode":       "midpoint",
    },
    "apd": {
        "col_simple":   "apd",
        "col_bootstrap": "mean_apd",
        "ylabel":       "Average pairwise distance",
        "title_label":  "Average Pairwise Distance (APD)",
        "x_mode":       "center",    # x = center directly
    },
}


# ---------------------------------------------------------------------------
# Shared multi-keyword plot
# ---------------------------------------------------------------------------

def plot_rolling_metric(
    results: Dict[str, pd.DataFrame],
    metric: str,
    
    out_dir: Path,
    window_years: int,
    step_years: int,
    bootstrap: bool = False,
    target_word: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 5),
    show_ci_band: bool = True,
    show_ci_errorbars: bool = False,
    formats: Tuple[str, ...] = ("png", "svg"),
) -> None:
    """
    Plot rolling metric results for one or more keywords in a single plot.

    Each keyword is rendered as a separate line. If bootstrap=True,
    confidence bands and/or error bars are shown per keyword.

    Args:
        results:            Dict mapping keyword -> DataFrame.
                            DataFrame must be output of the corresponding
                            rolling metric function (prt_rolling_continuous,
                            jsd_rolling_continuous, apd_rolling_continuous).
        metric:             One of "prt", "jsd", "apd".
       
        out_dir:            Output directory.
        window_years:       Used in plot title and filename.
        step_years:         Used in plot title and filename.
        bootstrap:          If True, expects mean/ci_low/ci_high columns.
                            If False, expects simple value column.
        target_word:        Optional — if provided, shown in plot title
                            (useful when plotting similarity-derived metrics
                            or when all keywords relate to a reference word).
        figsize:            Figure size in inches (width, height).
        show_ci_band:       If True (default), draw shaded CI band per keyword.
                            Only used when bootstrap=True.
        show_ci_errorbars:  If True, draw error bars per keyword.
                            Only used when bootstrap=True.
                            Can be combined with show_ci_band.
        formats:            File formats to save. Default: png, pdf, svg.
    """
    if metric not in _METRIC_CONFIG:
        raise ValueError(
            f"Unknown metric '{metric}'. Must be one of: "
            f"{list(_METRIC_CONFIG.keys())}"
        )

    if not results:
        raise ValueError("results dict is empty — nothing to plot.")

    cfg      = _METRIC_CONFIG[metric]
    val_col  = cfg["col_bootstrap"] if bootstrap else cfg["col_simple"]
    x_mode   = cfg["x_mode"]

    fig, ax = plt.subplots(figsize=figsize)

    for i, (keyword, df) in enumerate(results.items()):
        if df.empty:
            print(f"Skipping '{keyword}': empty DataFrame.")
            continue

        if val_col not in df.columns:
            print(f"Skipping '{keyword}': column '{val_col}' not found. "
                  f"Available: {list(df.columns)}")
            continue

        color = _COLORS[i % len(_COLORS)]

        # X axis
        if x_mode == "midpoint":
            if "center_from" not in df.columns or "center_to" not in df.columns:
                print(f"Skipping '{keyword}': missing center_from/center_to.")
                continue
            x = (df["center_from"] + df["center_to"]) / 2
        else:  # "center"
            if "center" not in df.columns:
                print(f"Skipping '{keyword}': missing center column.")
                continue
            x = df["center"]

        # Confidence band
        if bootstrap and show_ci_band and "ci_low" in df.columns:
            n_label = (f", n={df['n_samples'].iloc[0]}"
                       if "n_samples" in df.columns else "")
            ax.fill_between(
                x, df["ci_low"], df["ci_high"],
                alpha=0.12, color=color,
            )

        # Line with optional error bars
        if bootstrap and show_ci_errorbars and "ci_low" in df.columns:
            ax.errorbar(
                x, df[val_col],
                yerr=[
                    df[val_col] - df["ci_low"],
                    df["ci_high"] - df[val_col],
                ],
                fmt="o-", color=color,
                linewidth=1.5, markersize=4,
                capsize=3, elinewidth=0.8,
                label=keyword,
            )
        else:
            ax.plot(
                x, df[val_col],
                "o-", color=color,
                linewidth=1.5, markersize=4,
                label=keyword,
            )

    # Axis labels and title
    if x_mode == "midpoint":
        ax.set_xlabel("Year (midpoint between window centers)", fontsize=10)
    else:
        ax.set_xlabel("Window center year", fontsize=10)

    ax.set_ylabel(cfg["ylabel"], fontsize=10)

    title_parts = [cfg["title_label"]]
    if target_word:
        title_parts.append(f"reference: '{target_word}'")
    title_parts.append(f"window={window_years}yr, step={step_years}yr")
    ax.set_title(" — ".join(title_parts), fontsize=10, pad=12)

    # Grid
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)

    # Legend: inside if few keywords, outside if many
    if len(results) <= 4:
        ax.legend(fontsize=8)
    else:
        ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")

    plt.tight_layout()

    # Save
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix   = "bootstrap" if bootstrap else "simple"
    keywords_str = "_".join(list(results.keys())[:3])
    if len(results) > 3:
        keywords_str += f"_and_{len(results) - 3}_more"

    for ext in formats:
        path = (out_dir /
                f"{metric}_rolling_{keywords_str}"
                f"_w{window_years}_s{step_years}_{suffix}.{ext}")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved: {path}")

    plt.show()


# ---------------------------------------------------------------------------
# Convenience wrappers — one per metric
# ---------------------------------------------------------------------------

def plot_prt(
    results: Dict[str, pd.DataFrame],
    out_dir: Path,
    window_years: int,
    step_years: int,
    **kwargs,
) -> None:
    """Wrapper for plot_rolling_metric with metric='prt'."""
    plot_rolling_metric(
        results=results,
        metric="prt",
        
        out_dir=out_dir,
        window_years=window_years,
        step_years=step_years,
        **kwargs,
    )


def plot_jsd(
    results: Dict[str, pd.DataFrame],
    
    out_dir: Path,
    window_years: int,
    step_years: int,
    **kwargs,
) -> None:
    """Wrapper for plot_rolling_metric with metric='jsd'."""
    plot_rolling_metric(
        results=results,
        metric="jsd",
        
        out_dir=out_dir,
        window_years=window_years,
        step_years=step_years,
        **kwargs,
    )


def plot_apd(
    results: Dict[str, pd.DataFrame],
    
    out_dir: Path,
    window_years: int,
    step_years: int,
    **kwargs,
) -> None:
    """Wrapper for plot_rolling_metric with metric='apd'."""
    plot_rolling_metric(
        results=results,
        metric="apd",
        
        out_dir=out_dir,
        window_years=window_years,
        step_years=step_years,
        **kwargs,
    )




# ---------------------------------------------------------------------------
# PLot JSD and PRT with effective token size and document numbers
# ---------------------------------------------------------------------------


def _effective_n(df: pd.DataFrame) -> pd.Series:
    """Effective sample size n1*n2 / (n1+n2) for each boundary year."""
    n1 = df["n_tokens_from"]
    n2 = df["n_tokens_to"]
    denom = n1 + n2
    return (n1 * n2 / denom).where(denom > 0, 0.0)


def _min_n(df: pd.DataFrame) -> pd.Series:
    return df[["n_tokens_from", "n_tokens_to"]].min(axis=1)


def _on_year_grid(df: pd.DataFrame, years: np.ndarray) -> pd.DataFrame:
    """
    Reindex a result dataframe onto the full grid of boundary years.

    Boundary years that were skipped (too few tokens) are absent from the
    permutation functions' output. Putting them back as NaN rows makes
    matplotlib break lines and bands at the gaps instead of drawing a
    misleading straight line across them.
    """
    return (df.set_index("year")
              .reindex(pd.Index(years, name="year"))
              .reset_index())


def _plot_metric_panel(
    ax,
    df: pd.DataFrame,
    value_col: str,
    ylabel: str,
    label: str,
    ci: float,
    color: str,
    null_color: str,
    skip_color: str,
    mean_col: str | None = None,
) -> None:
    """One 'observed vs. permutation null' panel (shared by JSD and PRT)."""
    x = df["year"]

    # Null band and mean: what the metric looks like if there is NO change.
    ax.fill_between(x, df["null_low"], df["null_high"],
                    alpha=0.1, color=color,
                    label=f"Null band ({ci:.0f}%)")
    ax.plot(x, df["null_mean"], "--", color=color,
            linewidth=1.0, alpha=0.9, label="Null mean")

    # Observed curve, same line/marker style as the earlier plots.
    ax.plot(x, df[value_col], "o-", color=color,
            linewidth=1.5, markersize=4, label=label)

    # Horizontal line at the mean of the observed curve. Read from the
    # stored column if present (so plot and CSV agree); otherwise computed
    # from the observed values, which also works for older CSVs.
    # (After reindexing onto the year grid the constant column is NaN at
    # skipped years, so take its first non-missing value.)
    if mean_col is not None and mean_col in df.columns \
            and df[mean_col].notna().any():
        mean_val = float(df[mean_col].dropna().iloc[0])
    else:
        mean_val = float(df[value_col].mean())   # skips NaN
    ax.axhline(mean_val, color=color, linestyle="-.", linewidth=1.0,
               alpha=0.8, label=f"Mean {label} ({mean_val:.3f})")

    # Shade boundary years with no result (skipped for too few tokens).
    # missing = df.loc[df[value_col].isna(), "year"]
    # for i, t in enumerate(missing):
    #     ax.axvspan(t - 0.5, t + 0.5, color=skip_color, alpha=0.12,
    #                linewidth=0,
    #                label="Skipped (too few tokens)" if i == 0 else None)

    ax.set_ylabel(ylabel, fontsize=10)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)
    ax.legend(fontsize=8)


# def plot_jsd_prt_overview(
#     jsd_df: pd.DataFrame,
#     prt_df: pd.DataFrame,
#     keyword: str,
#     out_dir: Path,
#     half_window_years: int,
#     step_years: int = 1,
#     min_tokens: int =10,
#     ci: float = 95.0,
#     figsize: Tuple[int, int] = (12, 9),
#     jsd_color: str = "#2c7bb6",
#     prt_color: str = "#c8553d",
#     null_color: str = "#888888",
#     n_color: str = "#3a3a5a",
#     skip_color: str = "#c8553d",
# ) -> None:
#     """
#     Three stacked panels sharing the boundary-year x axis:

#         1. JSD vs. its permutation null band
#         2. PRT vs. its permutation null band
#         3. Effective sample size n1*n2 / (n1+n2) behind each point

#     Args:
#         jsd_df, prt_df:    DataFrames returned by the two boundary-permutation
#                            functions (columns: year, <metric>, null_mean,
#                            null_low, null_high, n_tokens_from, n_tokens_to).
#                            Both must use the same half_window_years and
#                            step_years. Load them with pd.read_csv if you
#                            saved them earlier.
#         keyword:           Target word (title and file name).
#         out_dir:           Output directory for the PNG/SVG.
#         half_window_years: Width of EACH side of the boundary (for the title).
#         step_years:        Step between boundary years (for the bar width).
#         ci:                Width (in percent) of the null band (for the legend).
#     """
#     needed = {"year", "null_mean", "null_low", "null_high",
#               "n_tokens_from", "n_tokens_to"}
#     for name, df, col in (("jsd_df", jsd_df, "jsd"), ("prt_df", prt_df, "prt")):
#         missing_cols = (needed | {col}) - set(df.columns)
#         if missing_cols:
#             raise ValueError(f"{name} is missing columns: {sorted(missing_cols)}")

#     out_dir = Path(out_dir)
#     out_dir.mkdir(parents=True, exist_ok=True)

#     # Common grid of boundary years covering both analyses, so the three
#     # panels line up even if one of them skipped more years than the other.
#     lo = int(min(jsd_df["year"].min(), prt_df["year"].min()))
#     hi = int(max(jsd_df["year"].max(), prt_df["year"].max()))
#     years = np.arange(lo, hi + 1, step_years)

#     jsd = _on_year_grid(jsd_df, years)
#     prt = _on_year_grid(prt_df, years)

#     fig, (ax_j, ax_p, ax_n) = plt.subplots(
#         3, 1, figsize=figsize,
#         gridspec_kw={"height_ratios": [3, 3, 1.3]},
#         sharex=True,
#     )

#     # ---- Panels 1 and 2: observed metric vs. null band -----------------
#     _plot_metric_panel(ax_j, jsd, "jsd", "JSD (base 2)", "JSD",
#                    ci, jsd_color, null_color, skip_color,
#                    mean_col="mean_jsd")
#     _plot_metric_panel(ax_p, prt, "prt", "PRT (1 / cosine similarity)", "PRT",
#                    ci, prt_color, null_color, skip_color,
#                    mean_col="mean_prt")

#     ax_j.set_title(
#         f"'{keyword}' — JSD and PRT vs. permutation null "
#         f"(±{half_window_years}yr around t)",
#         fontsize=10, pad=12,
#     )

#     # ---- Panel 3: effective sample size --------------------------------
#     # Bars: PRT uses every token. Line: JSD uses only non-outlier tokens
#     # (label != -1), so its effective n is lower whenever there are outliers.
    
#     ax_n.bar(prt["year"], _effective_n(prt),
#              width=step_years * 0.8, color=n_color, alpha=0.7,
#              label="Effective n_tokens")
#     ax_n.axhline(y=min_tokens, color=skip_color, linewidth=0.8,
#                          linestyle="--", label=f"min_tokens={min_tokens} per side")
#     # ax_n.plot(jsd["year"], _effective_n(jsd), "-", color=skip_color,
#     #           linewidth=1.2, label="Effective n (JSD, non-outlier tokens)")

#     ax_n.set_xlabel("Boundary year t", fontsize=10)
#     ax_n.set_ylabel("Effective n_tokens", fontsize=9)
#     ax_n.grid(axis="y", linestyle="--", alpha=0.4)
#     ax_n.legend(fontsize=8, loc="upper left")

#     plt.tight_layout()

#     for ext in ("png", "svg"):
#         path = (out_dir /
#                 f"{keyword}_jsd_prt_overview"
#                 f"_h{half_window_years}_s{step_years}.{ext}")
#         fig.savefig(path, dpi=150, bbox_inches="tight")
#         print(f"Saved plot: {path}")
#     plt.show()


def _has_docs(*dfs) -> bool:
    """True if at least one result table carries document counts."""
    return any({"n_docs_from", "n_docs_to"} <= set(d.columns) for d in dfs)


def _plot_docs_panel(
    ax,
    entries,                      # list of (df, tag, linestyle)
    before_color: str = "#7b3294",
    after_color: str = "#1b9e77",
    skip_color: str = "#c8553d",
) -> None:
    """
    Documents on each side of the boundary year, one pair of lines per entry.
    The min_docs threshold is drawn if the table stores it (min_docs column).
    Tables are expected to be reindexed onto the year grid, so lines break
    at skipped years.
    """
    min_docs = None
    for d, tag, ls in entries:
        if not {"n_docs_from", "n_docs_to"} <= set(d.columns):
            continue
        ax.plot(d["year"], d["n_docs_from"], ls, color=before_color,
                linewidth=1.3, label="Documents before t")
        ax.plot(d["year"], d["n_docs_to"], ls, color=after_color,
                linewidth=1.3, label="Documents after t")
        if "min_docs" in d.columns and d["min_docs"].notna().any():
            min_docs = float(d["min_docs"].dropna().iloc[0])

    if min_docs is not None:
        ax.axhline(min_docs, color=skip_color, linewidth=0.8, linestyle="--",
                   label=f"min_docs={int(min_docs)} per side")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Documents per side", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, ncol=2)

def plot_jsd_prt_overview(
    jsd_df: pd.DataFrame,
    prt_df: pd.DataFrame,
    keyword: str,
    out_dir: Path,
    half_window_years: int,
    step_years: int = 1,
    ci: float = 95.0,
    min_tokens: int = 10,
    figsize: Tuple[int, int] = (12, 9),
    jsd_color: str = "#2c7bb6",
    prt_color: str = "#c8553d",
    null_color: str = "#888888",
    n_color: str = "#3a3a5a",
    skip_color: str = "#c8553d",
) -> None:
    """
    Stacked panels sharing the boundary-year x axis:
        1. JSD vs. its permutation null band
        2. PRT vs. its permutation null band
        3. Effective sample size n1*n2 / (n1+n2) behind each point
        4. Documents before / after the boundary (only if the tables have
           n_docs_from / n_docs_to, i.e. come from the document-level
           permutation functions)
    """
    def _mask_untested(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
        """Blank the statistic and null columns of rows that were not tested.
        Counts are kept, so the token and document panels still show them."""
        if "tested" not in df.columns:      # tables from the token-level functions
            return df
        d = df.copy()
        cols = [c for c in (value_col, "null_mean", "null_low", "null_high",
                            "null_sd", f"{value_col}_excess", "p_value")
                if c in d.columns]
        d.loc[~d["tested"].fillna(False).astype(bool), cols] = np.nan
        return d

    needed = {"year", "null_mean", "null_low", "null_high",
              "n_tokens_from", "n_tokens_to"}
    for name, df, col in (("jsd_df", jsd_df, "jsd"), ("prt_df", prt_df, "prt")):
        missing_cols = (needed | {col}) - set(df.columns)
        if missing_cols:
            raise ValueError(f"{name} is missing columns: {sorted(missing_cols)}")

    # Common grid of boundary years, so the panels line up even if one
    # analysis skipped more years than the other.
    lo = int(min(jsd_df["year"].min(), prt_df["year"].min()))
    hi = int(max(jsd_df["year"].max(), prt_df["year"].max()))
    years = np.arange(lo, hi + 1, step_years)
    #jsd = _on_year_grid(jsd_df, years)
    jsd = _on_year_grid(_mask_untested(jsd_df, "jsd"), years)
    #prt = _on_year_grid(prt_df, years)
    prt = _on_year_grid(_mask_untested(prt_df, "prt"), years)

    ratios = [3, 3, 1.3]
    fig, axes = plt.subplots(
        len(ratios), 1,
        figsize=(figsize[0], figsize[1]),
        gridspec_kw={"height_ratios": ratios}, sharex=True)
    ax_j, ax_p, ax_n = axes[:3]

    # ---- Panels 1 and 2 -------------------------------------------------
    _plot_metric_panel(ax_j, jsd, "jsd", "JSD", "JSD",
                       ci, jsd_color, null_color, skip_color,
                       mean_col="mean_jsd")
    _plot_metric_panel(ax_p, prt, "prt", "PRT", "PRT",
                       ci, prt_color, null_color, skip_color,
                       mean_col="mean_prt")
    ax_j.set_title(
        f"'{keyword}' — JSD and PRT vs. permutation null "
        f"(±{half_window_years} years around y)", fontsize=10, pad=12)

    # ---- Panel 3: effective sample size ---------------------------------
    ax_n.bar(prt["year"], _min_n(prt), width=step_years * 0.8,
             color=n_color, alpha=0.7, label="Lesser frequency")
    if min_tokens is not None:
        ax_n.axhline(min_tokens, color=skip_color, linestyle="--",
                       linewidth=0.9, label=f"min_tokens={min_tokens} per side")
    ax_n.set_ylabel("Token frequency", fontsize=9)
    ax_n.grid(axis="y", linestyle="--", alpha=0.4)
    ax_n.legend(fontsize=8, loc="upper left")

    # ---- Panel 4: documents per side ------------------------------------
    # if has_docs:
    #     _plot_docs_panel(axes[3], [(prt, "PRT", "-")],
    #                      skip_color=skip_color)

    axes[-1].set_xlabel("Boundary year y", fontsize=10)
    plt.tight_layout()
    stem = f"{keyword}_jsd_prt_overview_h{half_window_years}_s{step_years}"
    _save_fig(fig, out_dir, stem)
    plt.show()

# ----------
# PLot JSD distribution
# -----------

def plot_jsd_distributions(
    tbl: pd.DataFrame,
    jsd_df: pd.DataFrame,
    year: int,
    keyword: str | None = None,
    out_dir: Path | None = None,
    half_window_years: int | None = None,
    figsize: Tuple[int, int] = (12, 6),
    before_color: str = "#c8553d",
    after_color: str = "#2c7bb6",
    cluster_names: List[str] | None = None,
) -> pd.DataFrame:
    """
    Compare the cluster distributions before and after one boundary year.

    Top panel:    grouped bars, proportion of tokens per cluster before
                  [t - h, t) and after [t, t + h).
    Bottom panel: each cluster's share of the total divergence, coloured by
                  the direction of the change (after colour = the cluster
                  grew, before colour = it shrank). This shows where the
                  change lies, and unlike the raw difference it weights
                  proportions the way the JSD does.

    Returns the per-cluster table (see jsd_distribution_table).
    """
   # tbl = jsd_distribution_table(jsd_df, year)
    names = _normalise_names(cluster_names)
    tbl["cluster_name"] = [_cluster_display(c, names) for c in tbl["cluster"]]
    row = jsd_df.loc[jsd_df["year"] == year].iloc[0]

    x = np.arange(len(tbl))
    width = 0.38

    fig, (ax, ax_c) = plt.subplots(
        2, 1, figsize=figsize,
        gridspec_kw={"height_ratios": [3, 2]}, sharex=True)

    # ---- Top: before / after distributions ------------------------------
    h = half_window_years
    before_lbl = f"Before: [t−{h}, t)" if h else "Before t"
    after_lbl  = f"After: [t, t+{h})" if h else "After t"
    if "n_tokens_from" in row.index:
        before_lbl += f" (n={int(row['n_tokens_from'])})"
        after_lbl  += f" (n={int(row['n_tokens_to'])})"

    ax.bar(x - width / 2, tbl["before"], width, color=before_color,
           alpha=0.8, label=before_lbl)
    ax.bar(x + width / 2, tbl["after"], width, color=after_color,
           alpha=0.8, label=after_lbl)

    # Title with the summary numbers, when the columns are available.
    parts = [f"t = {year}"]
    if "jsd" in row.index:
        parts.append(f"JSD = {row['jsd']:.3f}")
    if "null_mean" in row.index:
        parts.append(f"null mean = {row['null_mean']:.3f}")
    if "p_value" in row.index:
        parts.append(f"p = {row['p_value']:.3f}")
    name = f"'{keyword}' — " if keyword else ""
    ax.set_title(f"{name}cluster distributions around boundary year "
                 f"({', '.join(parts)})", fontsize=10, pad=12)
    ax.set_ylabel("Share of tokens", fontsize=10)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)
    ax.legend(fontsize=8)

    # ---- Bottom: contribution to the divergence -------------------------
    colors = np.where(tbl["change"] >= 0, after_color, before_color)
    ax_c.bar(x, tbl["contribution"], width=0.6, color=colors, alpha=0.8)

    # Label the change (in percentage points) on the largest contributors.
    for xi, (contrib, chg) in enumerate(zip(tbl["contribution"],
                                            tbl["change"])):
        if contrib >= 0.5 * tbl["contribution"].max():
            ax_c.annotate(f"{chg * 100:+.1f} pp", (xi, contrib),
                          ha="center", va="bottom", fontsize=8,
                          xytext=(0, 2), textcoords="offset points")

    ax_c.set_ylabel("Share of divergence", fontsize=9)
    ax_c.set_xlabel("Cluster", fontsize=10)
    ax_c.set_xticks(x)
    #ax_c.set_xticklabels(tbl["cluster"])
   
    # Rotate only when names are present, since they are longer than numbers.
    ax_c.set_xticklabels(tbl["cluster_name"],
                         rotation=30 if names else 0,
                         ha="right" if names else "center")
    
    ax_c.set_ylim(0, tbl["contribution"].max() * 1.2)
    ax_c.grid(axis="y", linestyle="--", alpha=0.4)

    # Small legend for the colour code (proxy artists).
    from matplotlib.patches import Patch
    ax_c.legend(handles=[Patch(color=after_color, alpha=0.8,
                               label="cluster grew (after > before)"),
                         Patch(color=before_color, alpha=0.8,
                               label="cluster shrank (after < before)")],
                fontsize=8)

    plt.tight_layout()

    
    stem = f"{keyword + '_' if keyword else ''}jsd_distributions_{year}"
    _save_fig(fig, out_dir, stem)
    plt.show()

    return tbl





def plot_target_vs_keywords(
    results: Dict[str, pd.DataFrame],
    target_word: str,
    out_dir: Path,
    window_years: int | None = None,
    step_years: int | None = None,
    min_tokens: int | None = None,
    ci: float = 95.0,
    null: str = "band",            # "band" | "mean" | "none"
    figsize: Tuple[int, int] = (12, 6),
) -> None:
    """
    Plot the similarity of target_word to each keyword (one line per keyword)
    with its permutation baseline, and token counts underneath.

    Args:
        results: dict keyword -> DataFrame from
                 compute_all_similarities_permutation().
        ci:      band width in percent, used only for the title/legend text
                 (the band itself is whatever the permutation run computed).
        null:    "band" draws null_low..null_high in the keyword's colour plus
                 a dotted null mean; "mean" draws only the dotted null mean;
                 "none" draws no baseline.
    """
    if not results:
        raise ValueError("results is empty.")
    if null not in ("band", "mean", "none"):
        raise ValueError("null must be 'band', 'mean' or 'none'.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prm = _read_params(
        results, ("window_years", "step_years", "ci", "min_tokens"),
        dict(window_years=window_years, step_years=step_years, ci=ci, min_tokens=min_tokens)
        )

    w, step, ci, min_tokens = int(prm["window_years"]), int(prm["step_years"]), float(prm["ci"]), int(prm["min_tokens"])
    

    keywords = list(results.keys())
    cmap = plt.get_cmap("tab10" if len(keywords) <= 10 else "tab20")
    color = {kw: cmap(i % cmap.N) for i, kw in enumerate(keywords)}

    def with_gaps(df: pd.DataFrame) -> pd.DataFrame:
        # Skipped windows become NaN rows, so lines and bands break at gaps.
        grid = np.arange(int(df["center"].min()),
                         int(df["center"].max()) + 1, step_years)
        return (df.set_index("center")
                  .reindex(pd.Index(grid, name="center"))
                  .reset_index())

    fig, (ax, ax_n) = plt.subplots(
        2, 1, figsize=figsize,
        gridspec_kw={"height_ratios": [3, 1.5]}, sharex=True)

    # ---- Top: similarity line and null baseline per keyword -------------
    for kw in keywords:
        d = with_gaps(results[kw])

        if null == "band":
            # Low alpha so overlapping bands of different keywords stay
            # readable; the band is the permutation null for this pair.
            ax.fill_between(d["center"], d["null_low"], d["null_high"],
                            color=color[kw], alpha=0.15, linewidth=0)
        if null in ("band", "mean"):
            ax.plot(d["center"], d["null_mean"], ":", color=color[kw],
                    linewidth=1.0, alpha=0.9)

        ax.plot(d["center"], d["similarity"], "o-", color=color[kw],
                linewidth=1.5, markersize=3, label=kw)

    suffix = {"band": f" — shaded: {ci:.0f}% permutation null band",
              "mean": " — dotted: permutation null mean",
              "none": ""}[null]
    ax.set_ylabel("Cosine similarity", fontsize=10)
    ax.set_title(
        f"Similarity of '{target_word}' to keywords "
        f"(window={w}yr, step={step}yr){suffix}",
        fontsize=10, pad=12)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)
    ax.legend(fontsize=8, ncol=2)

    # ---- Bottom: tokens per word ----------------------------------------
    n_target = None
    for kw in keywords:
        s = results[kw].set_index("center")["n_tokens_target"]
        n_target = s if n_target is None else n_target.combine_first(s)
    tdf = with_gaps(n_target.rename("n").rename_axis("center").reset_index())
    ax_n.plot(tdf["center"], tdf["n"], "-", color="black", linewidth=2.0,
              label=target_word)
    for kw in keywords:
        d = with_gaps(results[kw])
        ax_n.plot(d["center"], d["n_tokens_keyword"], "-", color=color[kw],
                  linewidth=1.2, label=kw)
    ax_n.axhline(min_tokens, color="#c8553d", linewidth=0.8, linestyle="--",
                 label=f"min_tokens={min_tokens}")
    ax_n.set_ylabel("Tokens in window", fontsize=9)
    ax_n.set_xlabel("Window centre (year)", fontsize=10)
    ax_n.grid(axis="y", linestyle="--", alpha=0.4)
    ax_n.legend(fontsize=8, ncol=3)

    plt.tight_layout()

    _save_fig(fig, out_dir, f"sim_{target_word}_vs_keywords_w{w}_s{step}")
    plt.show()

def _plot_prt_with_null(
    df: pd.DataFrame,
    side_counts: pd.DataFrame,
    keyword: str,
    out_dir: Path,
    half_window_years: int,
    step_years: int,
    min_tokens: int,
    ci: float,
    tokens_view: str = "effective",   # "effective" | "sides" | "both"
    log_tokens: bool = False,
    figsize: Tuple[int, int] = (12, 6),
    color: str = "#2c7bb6",
    null_color: str = "#888888",
    before_color: str = "#7b3294",
    after_color: str = "#1b9e77",
    eff_color: str = "#3a3a5a",
    skip_color: str = "#c8553d",
) -> None:
    """
    Two-panel plot sharing the boundary-year x axis.

    Top:    observed PRT vs. permutation null band.
    Bottom: sample size behind each point. By default this is the effective
            sample size n_eff = 1 / (1/n_before + 1/n_after) = n1*n2/(n1+n2).

    Why n_eff: the noise in a difference between two means scales with
    sqrt(1/n1 + 1/n2) = 1/sqrt(n_eff), so n_eff tracks the noise floor of
    the comparison. It is dominated by the smaller side, and always lies
    between min(n1, n2)/2 (equal sides) and min(n1, n2) (one side huge).

    Boundary years skipped for having too few tokens on either side are
    shaded in both panels.
    """
    if tokens_view not in ("effective", "sides", "both"):
        raise ValueError("tokens_view must be 'effective', 'sides' or 'both'.")

    out_dir = Path(out_dir)
    w = half_window_years
    x = df["year"]

    fig, (ax, ax_n) = plt.subplots(
        2, 1, figsize=figsize,
        gridspec_kw={"height_ratios": [3, 1.3]},
        sharex=True,
    )

    # ---- Top panel: PRT with null band ---------------------------------
    ax.fill_between(x, df["null_low"], df["null_high"],
                    alpha=0.2, color=color,
                    label=f"Null band ({ci:.0f}%)")
    ax.plot(x, df["null_mean"], "--", color=null_color,
            linewidth=1.0, label="Null mean")
    ax.plot(x, df["prt"], "o-", color=color,
            linewidth=1.5, markersize=4, label="PRT")

    ax.set_ylabel("PRT (1 / cosine similarity)", fontsize=10)
    ax.set_title(
        f"PRT vs. permutation null — '{keyword}' "
        f"(±{w}yr around t, step={step_years}yr)",
        fontsize=10, pad=12,
    )
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)

    # ---- Bottom panel: sample size behind each point -------------------
    sc = side_counts.sort_values("year").copy()

    # Effective sample size; the np.where guards against 0/0 in years
    # where both sides are empty.
    denom = sc["n_before"] + sc["n_after"]
    sc["n_eff"] = np.where(denom > 0,
                           sc["n_before"] * sc["n_after"] / denom,
                           0.0)

    if tokens_view in ("sides", "both"):
        # In "both" mode the side lines are thinner and fainter so the
        # effective n stays the main signal.
        lw    = 1.5 if tokens_view == "sides" else 0.8
        alpha = 1.0 if tokens_view == "sides" else 0.6
        ax_n.plot(sc["year"], sc["n_before"], "-", color=before_color,
                  linewidth=lw, alpha=alpha, label=f"Before: [t−{w}, t)")
        ax_n.plot(sc["year"], sc["n_after"], "-", color=after_color,
                  linewidth=lw, alpha=alpha, label=f"After: [t, t+{w})")
        # min_tokens is a per-side rule, so it only makes sense next to
        # the per-side lines (not next to n_eff alone).
        ax_n.axhline(y=min_tokens, color=skip_color, linewidth=0.8,
                     linestyle="--", label=f"min_tokens={min_tokens} per side")

    if tokens_view in ("effective", "both"):
        ax_n.fill_between(sc["year"], sc["n_eff"], alpha=0.12, color=eff_color)
        ax_n.plot(sc["year"], sc["n_eff"], "-", color=eff_color,
                  linewidth=1.5, label="Effective n = n₁n₂ / (n₁+n₂)")

    # Shade boundary years that were skipped (either side below
    # min_tokens), in both panels, so gaps in the PRT curve have a cause.
    skipped = sc[(sc["n_before"] < min_tokens) | (sc["n_after"] < min_tokens)]
    for i, t in enumerate(skipped["year"]):
        for a in (ax, ax_n):
            a.axvspan(t - step_years / 2, t + step_years / 2,
                      color=skip_color, alpha=0.12, linewidth=0,
                      label="Skipped (too few tokens)"
                      if (i == 0 and a is ax_n) else None)

    if log_tokens:
        ax_n.set_yscale("log")
    else:
        ax_n.set_ylim(bottom=0)

    ax_n.set_xlabel("Boundary year t", fontsize=10)
    ax_n.set_ylabel("Effective n" if tokens_view == "effective"
                    else "Tokens", fontsize=9)
    ax_n.grid(axis="y", linestyle="--", alpha=0.4)

    ax.legend(fontsize=8)
    ax_n.legend(fontsize=8, loc="upper left",
                ncol=2 if tokens_view != "effective" else 1)
    plt.tight_layout()

    stem = f"{keyword}_prt_permutation_h{w}_s{step_years}"
    _save_fig(fig, out_dir, stem)
    plt.show()

def _plot_jsd_with_null(
    df: pd.DataFrame,
    keyword: str,
    out_dir: Path,
    window_years: int,
    step_years: int,
    ci: float,
    figsize: Tuple[int, int] = (12, 4),
    color: str = "#2c7bb6",
    null_color: str = "#888888",
) -> None:
    """
    Plot observed JSD as a curve over time, with the permutation null band
    underneath. Styled to match _plot_continuous.

    X axis is the boundary year if the dataframe has a 'year' column
    (boundary version), otherwise the midpoint between the two window
    centres (consecutive-window version).
    """
    out_dir = Path(out_dir)

    if "year" in df.columns:
        x = df["year"]
        xlabel = "Boundary year t"
    else:
        x = (df["center_from"] + df["center_to"]) / 2
        xlabel = "Year (midpoint between window centers)"

    fig, ax = plt.subplots(figsize=figsize)

    # Null band: where JSD is expected to fall if there is NO real change.
    # Same alpha as the bootstrap CI band in _plot_continuous.
    ax.fill_between(x, df["null_low"], df["null_high"],
                    alpha=0.2, color=color,
                    label=f"Null band ({ci:.0f}%)")

    # Null mean: the noise baseline (finite-sample bias of JSD).
    ax.plot(x, df["null_mean"], "--", color=null_color,
            linewidth=1.0, label="Null mean")

    # Observed JSD: identical line/marker style to _plot_continuous.
    ax.plot(x, df["jsd"], "o-", color=color,
            linewidth=1.5, markersize=4, label="JSD")

    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel("JSD (base 2)", fontsize=10)
    ax.set_title(
        f"JSD vs. permutation null — '{keyword}' "
        f"(window={window_years}yr, step={step_years}yr)",
        fontsize=10, pad=12,
    )
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)
    ax.legend(fontsize=8)
    plt.tight_layout()
    stem = f"{keyword}_jsd_permutation_w{window_years}_s{step_years}"
    _save_fig(fig, out_dir, stem)
    plt.show()

#### PLot embeddings #####

def plot_vectors(ax, embeddings_2d, keyword, occurrences, strategy_name):
    """Draw the time-bin scatter onto a given axis."""
    time_bins = rebucket(keyword, occurrences, strategy_name)
    unique_bins = sorted(set(time_bins))
    color_map = dict(zip(unique_bins, plt.cm.viridis(np.linspace(0, 1, len(unique_bins)))))
    time_bins_arr = np.array(time_bins)

    for bin_label in unique_bins:
        mask = time_bins_arr == bin_label
        ax.scatter(
            embeddings_2d[mask, 0], embeddings_2d[mask, 1],
            color=color_map[bin_label],
            label=bin_label,
            alpha=0.5, s=15,
        )

    ax.legend(title='Time bin', loc='best', fontsize=8)
    ax.set_title(f'{keyword}: by time bin')

from matplotlib.lines import Line2D

def _normalise_names(cluster_names) -> dict:
    """List/tuple (position = cluster label) or dict (int or str keys)
    -> {'0': 'name', ...}. None gives an empty dict."""
    if cluster_names is None:
        return {}
    if isinstance(cluster_names, dict):
        return {str(k): str(v) for k, v in cluster_names.items()}
    return {str(i): str(n) for i, n in enumerate(cluster_names)}


def _cluster_display(label, names: dict) -> str:
    """'0_name' if a name is known for the cluster, else just the label."""
    name = names.get(str(label))
    return f"{label}_{name}" if name else str(label)


def plot_clusters(ax, embeddings_2d, labels, keyword,
                  cluster_names=None, legend=False):
    """
    Draw the cluster scatter onto a given axis. Returns (scatter, n_clusters).

    cluster_names: list (position = cluster label) or dict {label: name}.
    legend:        if True, draw a legend with one entry per cluster, named
                   '<label>_<name>' (and the outliers), instead of relying
                   on a colorbar. For a named colorbar, use name_colorbar().
    """
    labels = np.asarray(labels)
    unique_labels = sorted(set(labels))
    cluster_labels = [l for l in unique_labels if l >= 0]
    n_clusters = len(cluster_labels)
    cmap = plt.get_cmap('tab20', n_clusters)
    names = _normalise_names(cluster_names)

    # Outliers first (underneath)
    outlier_mask = labels == -1
    if outlier_mask.any():
        ax.scatter(
            embeddings_2d[outlier_mask, 0], embeddings_2d[outlier_mask, 1],
            c='lightgrey', alpha=0.3, s=10, label='Outliers (-1)',
        )

    # Clusters
    cluster_mask = labels >= 0
    scatter = ax.scatter(
        embeddings_2d[cluster_mask, 0], embeddings_2d[cluster_mask, 1],
        c=labels[cluster_mask],
        cmap=cmap,
        vmin=-0.5, vmax=n_clusters - 0.5,
        alpha=0.6, s=20,
    )

    if legend:
        # Cluster l is drawn with cmap((l + 0.5) / n_clusters), given the
        # vmin/vmax above, so the legend colours match the points.
        handles = [
            Line2D([], [], marker='o', linestyle='', markersize=6, alpha=0.8,
                   color=cmap((l + 0.5) / n_clusters),
                   label=_cluster_display(l, names))
            for l in cluster_labels
        ]
        if outlier_mask.any():
            handles.insert(0, Line2D([], [], marker='o', linestyle='',
                                     markersize=6, color='lightgrey',
                                     label='Outliers (-1)'))
        ax.legend(handles=handles, loc='best', fontsize=8)
    elif outlier_mask.any():
        ax.legend(loc='best', fontsize=8)   # as before: outliers only

    ax.set_title(f'Usage clusters for "{keyword}" (n={len(embeddings_2d)})')
    return scatter, n_clusters


def name_colorbar(cbar, n_clusters, cluster_names=None):
    """Replace the numeric colorbar ticks with '<label>_<name>'."""
    names = _normalise_names(cluster_names)
    ticks = list(range(n_clusters))
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([_cluster_display(i, names) for i in ticks])

def plot_cluster_distribution(keyword, distributions, out_dir=None,
                              cluster_names=None, alpha=0.8, n_clusters=None):
    """
    Parameters:
        distributions: DataFrame (time_bins x clusters), normalized or raw counts
        cluster_names: list (position = cluster label) or dict {label: name};
                       legend entries read '<label>_<name>'. Clusters without
                       a name show just their label.
        alpha:         bar opacity (0.6 matches the scatter in plot_clusters).
        n_clusters:    palette size. Defaults to the number of columns; pass
                       the second return value of plot_clusters if the
                       distribution holds only a subset of the clusters, so
                       the colours stay identical.
    """
    
    fig, ax = plt.subplots(figsize=(12, 6))

    bins     = distributions.index.tolist()
    clusters = distributions.columns.tolist()
    x        = np.arange(len(bins))
    names    = _normalise_names(cluster_names)

    # Same palette and the same label -> colour mapping as plot_clusters:
    # there, vmin=-0.5 and vmax=n_clusters-0.5 mean that cluster l is drawn
    # with cmap((l + 0.5) / n_clusters). Using that exact formula (instead of
    # the column position) keeps the colours identical in both plots, even
    # if a cluster is missing from the table.
    n_pal = n_clusters if n_clusters is not None else len(clusters)
    cmap  = plt.get_cmap('tab20', n_pal)

    def color_of(label, position):
        try:
            return cmap((int(label) + 0.5) / n_pal)
        except (TypeError, ValueError):      # non-numeric column labels
            return cmap((position + 0.5) / n_pal)

    bottom = np.zeros(len(bins))
    for i, cluster in enumerate(clusters):
        values = distributions[cluster].values
        ax.bar(x, values, bottom=bottom,
               color=color_of(cluster, i), alpha=alpha,
               label=_cluster_display(cluster, names),
               edgecolor='none', width=0.6)
        bottom += values

    ax.set_xticks(x)
    ax.set_xticklabels(bins, rotation=45, ha='right')
    ax.set_xlabel('Time Bin')
    ax.set_ylabel('Proportion' if distributions.values.max() <= 1 else 'Count')
    ax.set_title(f'Word usage of "{keyword}" over time')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title='Cluster')
    
    stem = f"{keyword}_cluster_distribution"
    _save_fig(fig, out_dir, stem)
    plt.tight_layout()
    plt.show()


# def plot_clusters(ax, embeddings_2d, labels, keyword):
#     """Draw the cluster scatter onto a given axis. Returns the scatter (for the colorbar)."""
#     labels = np.asarray(labels)
#     unique_labels = sorted(set(labels))
#     n_clusters = len([l for l in unique_labels if l >= 0])
#     cmap = plt.get_cmap('tab20', n_clusters)

#     # Outliers first (underneath)
#     outlier_mask = labels == -1
#     if outlier_mask.any():
#         ax.scatter(
#             embeddings_2d[outlier_mask, 0], embeddings_2d[outlier_mask, 1],
#             c='lightgrey', alpha=0.3, s=10, label='Outliers (-1)',
#         )
#         ax.legend(loc='best', fontsize=8)

#     # Clusters
#     cluster_mask = labels >= 0
#     scatter = ax.scatter(
#         embeddings_2d[cluster_mask, 0], embeddings_2d[cluster_mask, 1],
#         c=labels[cluster_mask],
#         cmap=cmap,
#         vmin=-0.5, vmax=n_clusters - 0.5,
#         alpha=0.6, s=20,
#     )
#     ax.set_title(f'Usage clusters for "{keyword}" (n={len(embeddings_2d)})')
#     return scatter, n_clusters


# def visualize_embeddings_time_clusters(embeddings_2d, labels, keyword, occurrences, strategy_name, out_dir=None):
#     fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(20, 8))

#     plot_vectors(ax_left, embeddings_2d, keyword, occurrences, strategy_name)
#     scatter, n_clusters = plot_clusters(ax_right, embeddings_2d, labels, keyword)

#     fig.colorbar(scatter, ax=ax_right, label='Cluster', ticks=range(n_clusters))
#     fig.tight_layout()

#     if out_dir:
#         out_dir = Path(out_dir)
#         out_dir.mkdir(parents=True, exist_ok=True)
#         fig.savefig(out_dir / f"pca_clusters_{keyword}.svg", bbox_inches='tight')

#     plt.show()

def visualize_embeddings_time_clusters(embeddings_2d, labels, keyword, occurrences, strategy_name, out_dir=None, cluster_names = None, cluster_legend=True):
    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(16, 8), layout='constrained'
    )
    fig.get_layout_engine().set(w_pad=0.2, wspace=0.12)  # bigger gap between panels

    plot_vectors(ax_left, embeddings_2d, keyword, occurrences, strategy_name)
    scatter, n_clusters = plot_clusters(ax_right, embeddings_2d, labels, keyword, cluster_names=cluster_names, legend=cluster_legend)

    # Make both plot boxes square

    for ax in (ax_left, ax_right):
        ax.set_box_aspect(1)
        #ax.set_aspect('equal', adjustable='datalim')

    fig.colorbar(scatter, ax=ax_right, label='Cluster', ticks=range(n_clusters), shrink=0.8)

    if out_dir:
        stem = f"pca_clusters_{keyword}"
        _save_fig(fig, out_dir, stem)

    plt.show()

# def _save_figure(fig, out_dir, name):
#     out_dir = Path(out_dir)
#     out_dir.mkdir(parents=True, exist_ok=True)
#     for ext in ("png", "pdf"):
#         path = out_dir / f"{name}.{ext}"
#         fig.savefig(path, dpi=150, bbox_inches="tight")
#         print(f"Saved plot: {path}")

##
## Plot multiple keywords at once
##

def _read_params(results: Dict[str, pd.DataFrame], names, given: dict) -> dict:
    """
    Read run parameters from the result dataframes (constant columns).
    Raises if the dataframes disagree, or if an explicit argument conflicts
    with the data. Falls back to the explicit argument for older results
    that lack the columns.
    """
    params = {}
    for p in names:
        found = set()
        for df in results.values():
            if p in df.columns:
                found.update(df[p].dropna().unique().tolist())
        if len(found) > 1:
            raise ValueError(
                f"Results were computed with different {p}: {sorted(found)}")
        from_data = found.pop() if found else None
        explicit = given.get(p)
        if (explicit is not None and from_data is not None
                and explicit != from_data):
            raise ValueError(
                f"{p}={explicit} was passed, but the results were computed "
                f"with {p}={from_data}.")
        value = explicit if explicit is not None else from_data
        if value is None:
            raise ValueError(
                f"{p} is not stored in the results; pass it explicitly.")
        params[p] = value
    return params


def plot_prt_multi_keywords(
    results: Dict[str, pd.DataFrame],
    out_dir: Path,
    null: str = "band",            # "band" | "mean" | "none"
    log_tokens: bool = False,
    figsize: Tuple[int, int] = (12, 6),
    half_window_years: int | None = None,
    step_years: int | None = None,
    ci: float | None = None,
    min_tokens: int | None = None,
) -> None:
    """
    Plot observed PRT per boundary year for several keywords in one figure,
    each with its own permutation null, and the effective sample size
    underneath.

    Args:
        results:    dict keyword -> DataFrame from prt_boundary_permutation().
        null:       "band" draws null_low..null_high in the keyword's colour
                    plus a dotted null mean; "mean" only the dotted null mean;
                    "none" no baseline.
        log_tokens: log scale for the effective-n panel.
        file_stem:  optional file name stem; default is built from the
                    parameters.

    Top panel:    PRT of every keyword vs. its null (one colour per keyword).
    Bottom panel: effective n = n1*n2/(n1+n2) behind each point, one line per
                  keyword. Boundary years skipped for too few tokens are
                  missing from the results, so lines and bands break there.
    """
    if not results:
        raise ValueError("results is empty.")
    if null not in ("band", "mean", "none"):
        raise ValueError("null must be 'band', 'mean' or 'none'.")

    prm = _read_params(
        results, ("half_window_years", "step_years", "ci", "min_tokens"),
        dict(half_window_years=half_window_years, step_years=step_years, ci=ci, min_tokens=min_tokens)
        )
    w, step, ci, min_tokens = int(prm["half_window_years"]), int(prm["step_years"]), float(prm["ci"]), int(prm["min_tokens"])

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    keywords = list(results.keys())
    cmap = plt.get_cmap("tab10" if len(keywords) <= 10 else "tab20")
    color = {kw: cmap(i % cmap.N) for i, kw in enumerate(keywords)}

    def with_gaps(df: pd.DataFrame) -> pd.DataFrame:
        # Put skipped boundary years back as NaN rows so lines and bands
        # break at gaps instead of connecting across them.
        grid = np.arange(int(df["year"].min()), int(df["year"].max()) + 1, step)
        return (df.set_index("year")
                  .reindex(pd.Index(grid, name="year"))
                  .reset_index())

    fig, (ax, ax_n) = plt.subplots(
        2, 1, figsize=figsize,
        gridspec_kw={"height_ratios": [3, 1.3]}, sharex=True)

    # ---- Top: PRT and null baseline per keyword -------------------------
    for kw in keywords:
        d = with_gaps(results[kw])
        if null == "band":
            ax.fill_between(d["year"], d["null_low"], d["null_high"],
                            color=color[kw], alpha=0.15, linewidth=0)
        if null in ("band", "mean"):
            ax.plot(d["year"], d["null_mean"], ":", color=color[kw],
                    linewidth=1.0, alpha=0.9)
        ax.plot(d["year"], d["prt"], "o-", color=color[kw],
                linewidth=1.5, markersize=3, label=kw)
       

    suffix = {"band": f" — shaded: {ci:.0f}% permutation null band",
              "mean": " — dotted: permutation null mean",
              "none": ""}[null]
    ax.set_ylabel("PRT (1 / cosine similarity)", fontsize=10)
    ax.set_title(
        f"PRT vs. permutation null (±{w}yr around t, step={step}yr){suffix}",
        fontsize=10, pad=12)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)
    ax.legend(fontsize=8, ncol=2)

    # ---- Bottom: effective sample size per keyword ----------------------
    for kw in keywords:
        d = with_gaps(results[kw])
        n1, n2 = d["n_tokens_from"], d["n_tokens_to"]
        n_eff = (n1 * n2 / (n1 + n2)).where((n1 + n2) > 0)
        ax_n.plot(d["year"], n_eff, "-", color=color[kw], linewidth=1.3,
                  label=kw)

    if log_tokens:
        ax_n.set_yscale("log")
    else:
        ax_n.set_ylim(bottom=0)
    ax_n.axhline(y=min_tokens, color=color[kw], linewidth=0.8,
                                 linestyle="--", label=f"min_tokens={min_tokens} per side")
    ax_n.set_ylabel("Effective n", fontsize=9)
    ax_n.set_xlabel("Boundary year t", fontsize=10)
    ax_n.grid(axis="y", linestyle="--", alpha=0.4)
    ax_n.legend(fontsize=8, ncol=3)

    plt.tight_layout()

    stem = f"prt_multi_keywords_h{w}_s{step}"
    _save_fig(fig, out_dir, stem)
    plt.show()

def plot_similarity_with_null(
    df: pd.DataFrame,
    target_word: str,
    keyword: str,
    out_dir: Path,
    window_years: int,
    step_years: int,
    min_tokens: int,
    ci: float,
    figsize: Tuple[int, int] = (12, 6),
    color: str = "#2c7bb6",
    null_color: str = "#2c7bb6",
    target_color: str = "#7b3294",
    keyword_color: str = "#1b9e77",
    skip_color: str = "#c8553d",
) -> None:
    """
    Two panels sharing the window-centre axis:
      top:    similarity vs. permutation baseline (null mean and band)
      bottom: tokens of each word in the window, with min_tokens
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Put skipped windows back as NaN rows so lines and bands break at gaps.
    grid = np.arange(int(df["center"].min()), int(df["center"].max()) + 1,
                     step_years)
    d = (df.set_index("center")
           .reindex(pd.Index(grid, name="center"))
           .reset_index())
    x = d["center"]

    fig, (ax, ax_n) = plt.subplots(
        2, 1, figsize=figsize,
        gridspec_kw={"height_ratios": [3, 1.3]},
        sharex=True,
    )

    ax.fill_between(x, d["null_low"], d["null_high"], alpha=0.2,
                    color=null_color, label=f"Null band ({ci:.0f}%)")
    ax.plot(x, d["null_mean"], "--", color=null_color, linewidth=1.0,
            label="Null mean")
    ax.plot(x, d["similarity"], "o-", color=color, linewidth=1.5,
            markersize=4, label="Similarity")
    ax.set_ylabel("Cosine similarity", fontsize=10)
    ax.set_title(
        f"'{target_word}' vs '{keyword}' — similarity vs. permutation "
        f"baseline (window={window_years}yr, step={step_years}yr)",
        fontsize=10, pad=12,
    )
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)
    ax.legend(fontsize=8)

    ax_n.plot(x, d["n_tokens_target"], "-", color=target_color,
              linewidth=1.5, label=target_word)
    ax_n.plot(x, d["n_tokens_keyword"], "-", color=keyword_color,
              linewidth=1.5, label=keyword)
    ax_n.axhline(min_tokens, color=skip_color, linewidth=0.8, linestyle="--",
                 label=f"min_tokens={min_tokens}")
    ax_n.set_ylabel("Tokens in window", fontsize=9)
    ax_n.set_xlabel("Window centre (year)", fontsize=10)
    ax_n.grid(axis="y", linestyle="--", alpha=0.4)
    ax_n.legend(fontsize=8)

    plt.tight_layout()

    stem = (f"sim_{target_word}_vs_{keyword}"
            f"_w{window_years}_s{step_years}_permutation")
    _save_fig(fig, out_dir, stem)
    plt.show()


def plot_freq_per_bin(
    freq_by_bin,
    word,
    freq_total,
    strategy_name,
    out_dir=None,
    doc_df: pd.DataFrame | None = None,
    doc_value: str = "relative",     # "relative" (% of documents) | "count"
    token_color: str = "#6eb5c8",
    doc_color: str = "#d98a6e",
):
    """
    Term frequency of `word` per time bin.

    Without doc_df: the original plot of token counts.
    With doc_df (from keyword_doc_frequencies):
        twin_axis=True   one plot, token counts on the left axis and
                         documents on the right axis, as side-by-side bars
        twin_axis=False  two panels next to each other
    doc_value chooses the document measure: "relative" (percentage of the
    corpus documents in that decade) or "count" (documents containing the
    word).
    """
    if doc_value not in ("relative", "count"):
        raise ValueError("doc_value must be 'relative' or 'count'.")

    word_freq  = freq_by_bin[word]
    total_freq = freq_total[word]
    bins   = sorted(word_freq.keys())
    counts = np.array([word_freq[b] for b in bins], dtype=float)
    x = np.arange(len(bins))

    # ---- Document values per bin, matched by decade LABEL -----------------
    if doc_df is not None:
        d = doc_df.set_index("decade").reindex(bins)
        if d["n_docs"].isna().all():
            print(f"WARNING: no bin matches the decades in doc_df "
                  f"({list(doc_df['decade'][:3])}...); check the key types.")
        if doc_value == "relative":
            doc_vals = (d["rel_doc_freq"] * 100).to_numpy()
            doc_label = "Documents containing the word (%)"
        else:
            doc_vals = d["n_docs"].to_numpy(dtype=float)
            doc_label = "Documents containing the word"
        docs_total = d["n_docs"].sum()

    def finish_axis(a):
        a.set_xticks(x)
        a.set_xticklabels(bins, rotation=45, ha="right")
        a.set_xlabel("Time Bin")

    if doc_df is None:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(x, counts, color=token_color, edgecolor="none")
        ax.set_ylabel("Term frequency")
        ax.set_title(f"Term frequency of {word} per time bin (total = {total_freq})")
        finish_axis(ax)

    else:
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 4))
        ax.bar(x, counts, color=token_color, edgecolor="none")
        ax.set_ylabel("Relative term frequency")
        ax.set_title(f"Realtive term frequency of {word} (total = {total_freq})", fontsize=10)
        ax2.bar(x, doc_vals, color=doc_color, edgecolor="none")
        ax2.set_ylabel(doc_label)
        ax2.set_title(f"Document frequency of {word} (total = {docs_total})", fontsize=10)
        finish_axis(ax)
        finish_axis(ax2)

    plt.tight_layout()
    
    suffix = "" if doc_df is None else "_docs"
    stem = f"freq_by_bin_{word}_{strategy_name}{suffix}"
    _save_fig(fig, out_dir, stem)
    plt.show()


def _cluster_colors(clusters, n_pal):
    """Same label -> colour mapping as plot_clusters."""
    cmap = plt.get_cmap('tab20', n_pal)
    colors = []
    for i, c in enumerate(clusters):
        try:
            colors.append(cmap((int(c) + 0.5) / n_pal))
        except (TypeError, ValueError):          # non-numeric labels
            colors.append(cmap((i + 0.5) / n_pal))
    return colors


def _save_fig(fig, out_dir, stem):
    if out_dir:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
                path = out_dir / f"{stem}.{ext}"
                fig.savefig(path, dpi=150, bbox_inches="tight")
                print(f"Saved plot: {path}")


# --------------------------------------------------------------------------
# Option 1: stack the existing bins, joined by sloped lines
# --------------------------------------------------------------------------

def plot_cluster_stack(keyword, distributions, out_dir=None,
                       cluster_names=None, alpha=0.8, n_clusters=None):
    """
    Stack plot of the cluster distributions (time_bins x clusters).
    Each bin is one point; neighbouring bins are joined by straight lines.
    """
    bins     = distributions.index.tolist()
    clusters = distributions.columns.tolist()
    names    = _normalise_names(cluster_names)
    colors   = _cluster_colors(clusters, n_clusters or len(clusters))
    x        = np.arange(len(bins))

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.stackplot(x, distributions.T.values, colors=colors, alpha=alpha,
                 labels=[_cluster_display(c, names) for c in clusters])
    ax.set_xticks(x)
    ax.set_xticklabels(bins, rotation=45, ha="right")
    ax.set_xlim(0, len(bins) - 1)
    ax.set_xlabel("Time Bin")
    ax.set_ylabel("Proportion")
    ax.set_title(f'Word usage of "{keyword}" over time')
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", title="Cluster")
    plt.tight_layout()
    _save_fig(fig, out_dir, f"{keyword}_cluster_stack")
    plt.show()


# --------------------------------------------------------------------------
# Option 3: rolling windows computed from the occurrences
# --------------------------------------------------------------------------

def plot_cluster_stack_rolling(keyword, occurrences, labels, out_dir=None,
                               window_years=20, step_years=1, min_tokens=10,
                               cluster_names=None, alpha=0.8, n_clusters=None):
    """
    Stack plot of the cluster distribution in a rolling window of
    `window_years`, moved forward by `step_years` and plotted at the window
    midpoint. Outliers (label -1) are dropped; windows with fewer than
    min_tokens tokens are left as gaps.
    """
    labels = np.asarray(labels)
    years  = np.array([extract_year(o[3]) for o in occurrences[keyword]])
    keep   = labels != -1
    years, labels = years[keep], labels[keep]

    clusters, idx = np.unique(labels, return_inverse=True)  # idx: cluster position per token
    starts = np.arange(years.min(), years.max() - window_years + 2, step_years)

    shares = np.full((len(clusters), len(starts)), np.nan)
    for j, s in enumerate(starts):
        m = (years >= s) & (years < s + window_years)
        if m.sum() >= min_tokens:
            shares[:, j] = np.bincount(idx[m], minlength=len(clusters)) / m.sum()
    print(f"Skipped {int(np.isnan(shares[0]).sum())} of {len(starts)} windows "
          f"with fewer than {min_tokens} tokens.")

    names  = _normalise_names(cluster_names)
    colors = _cluster_colors(clusters, n_clusters or len(clusters))

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.stackplot(starts + window_years / 2, shares, colors=colors, alpha=alpha,
                 labels=[_cluster_display(c, names) for c in clusters])
    ax.set_xlabel("Window midpoint (year)")
    ax.set_ylabel("Proportion")
    ax.set_title(f'Word usage of "{keyword}" over time '
                 f'(window={window_years}yr, step={step_years}yr)')
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", title="Cluster")
    plt.tight_layout()
    _save_fig(fig, out_dir, f"{keyword}_cluster_stack_rolling_w{window_years}_s{step_years}")
    plt.show()

# **Use:**
# jsd_df = jsd_boundary_permutation(occurrences, labels, keyword, out_dir,
#                                   half_window_years=10, seed=1)
# prt_df = prt_boundary_permutation(embeddings, occurrences, keyword, out_dir,
#                                   half_window_years=10, seed=1)

# plot_jsd_prt_overview(jsd_df, prt_df, keyword, out_dir, half_window_years=10)