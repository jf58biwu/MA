import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from functools import partial, wraps
from pathlib import Path
from typing import Dict, Optional, Tuple, List
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from utils import rebucket, extract_year


# ---------------------------------------------------------------------------
# Labels (one dictionary per language)
# ---------------------------------------------------------------------------
# {placeholders} are filled by _t(); literal braces (mathtext) are doubled.
# b = boundary year, c = centre year, L = window size, s = step size.

LABELS = {
    "de": {
        # general
        "boundary_year": "Grenzjahr $b$",
        "centre_year": "Zentrumsjahr $c$",
        "cluster": "Cluster",
        "time_bin": "Jahrzehnt",
        "proportion": "Anteil",
        "count": "Anzahl",
        "outliers": "Ausreißer (−1)",
        "params": "$L$ = {L}, $s$ = {s}",
        "pp": "pp",
        # corpus stats
        "decade": "Jahrzehnt",
        "total": "Gesamt",
        "n_documents": "Anzahl der Dokumente",
        "n_tokens": "Anzahl der Tokens",
        "docs_by_category_title": "Anzahl der Dokumente je Jahrzehnt und {category}",
        "tokens_by_category_title": "Anzahl der Tokens je Jahrzehnt und {category}",

        # metrics and null distribution
        "jsd": "JSD",
        "prt": "PRT",
        "cosine_sim": "Kosinusähnlichkeit",
        "similarity": "Ähnlichkeit",
        "null_band": "Nullband ({ci:.0f} %)",
        "null_mean": "Null-Mittelwert",
        "mean_of": "Mittelwert {name} ({value:.3f})",
        "note_band": "schattiert: {ci:.0f}-%-Nullband",
        "note_mean": "gepunktet: Null-Mittelwert",
        "not_tested": "Nicht getestet (zu wenige Tokens/Dokumente)",
        "skipped": "Nicht getestet (zu wenige Tokens)",
        "year_midpoint": "Jahr (Mitte zwischen den Fensterzentren)",
        # counts
        "tokens": "Tokens",
        "tokens_before": "Tokens vor $b$: [$b-L$, $b$)",
        "tokens_after": "Tokens ab $b$: [$b$, $b+L$)",
        "docs_before": "Dokumente vor $b$",
        "docs_after": "Dokumente ab $b$",
        "docs_per_side": "Dokumente je Seite",
        "n_min": "$n_{{min}}$ = {n}",
        "d_min": "$d_{{min}}$ = {n}",
        "effective_n": "Effektives $n$ = $n_1 n_2 / (n_1+n_2)$",
        "effective_n_short": "Effektives $n$",
        "tokens_in_window": "Tokens im Fenster",
        # titles
        "overview_title": "${keyword}$: JSD und PRT gegenüber Nullverteilung",
        "prt_title": "PRT gegenüber Nullverteilung — ${keyword}$",
        "jsd_title": "JSD gegenüber Nullverteilung — ${keyword}$",
        "prt_multi_title": "PRT gegenüber Nullverteilung",
        "sim_multi_title": "Ähnlichkeit von ${target}$ zu Kandidatenwörtern",
        "sim_pair_title": "${target}$ und ${keyword}$: Ähnlichkeit gegenüber Nullverteilung",
        "dist_title": "Clusterverteilungen um das Grenzjahr $b = {year}$",
        "clusters_title": "Verwendungscluster für ${keyword}$ (n = {n})",
        "by_time_bin": "${keyword}$ nach Zeitfenster",
        "usage_title": "Wortverwendung von ${keyword}$ im Zeitverlauf",
        # JSD distributions
        "before_window": "Vor $b$: [$b-L$, $b$)",
        "after_window": "Ab $b$: [$b$, $b+L$)",
        "n_suffix": " (n = {n})",
        "b_eq": "$b$ = {b}",
        "L_eq": "$L$ = {L}",
        "jsd_eq": "JSD = {v:.3f}",
        "null_mean_eq": "Null-Mittelwert = {v:.3f}",
        "p_eq": "$p$ = {v:.3f}",
        "share_tokens": "Anteil der Tokens",
        "share_divergence": "Anteil an Divergenz",
        "grew": "Cluster-Anteil steigt (ab $b$ > vor $b$)",
        "shrank": "Cluster-Anteil sinkt (ab $b$ < vor $b$)",
        # frequencies
        "term_freq": "Tokenfrequenz",
        "term_freq_title": "Tokenfrequenz von {word} pro Jahrzehnt (gesamt = {total})",
        "rel_term_freq": "Relative Tokenfrequenz",
        "rel_term_freq_title": "Relative Termfrequenz von {word} ($n$ = {total})",
        "docs_with_word": "Dokumente mit dem Wort",
        "docs_with_word_pct": "Relative Dokumentfrequenz (%)",
        "doc_freq_title": "Dokumentfrequenz von {word} ($n$ = {total})",
    },
    "en": {
        "boundary_year": "Boundary year $b$",
        "centre_year": "Centre year $c$",
        "cluster": "Cluster",
        "time_bin": "Time bin",
        "proportion": "Proportion",
        "count": "Count",
        "outliers": "Outliers (−1)",
        "params": "window size $L$ = {L} years, step $s$ = {s}",
        "pp": "pp",
        # corpus stats
        "decade": "Decade",
        "total": "Total",
        "n_documents": "Number of documents",
        "n_tokens": "Number of tokens",
        "docs_by_category_title": "Number of documents per decade and {category}",
        "tokens_by_category_title": "Number of tokens per decade and {category}",
        "jsd": "JSD",
        "prt": "PRT (1 / cosine similarity)",
        "cosine_sim": "Cosine similarity",
        "similarity": "Similarity",
        "null_band": "Null band ({ci:.0f}%)",
        "null_mean": "Null mean",
        "mean_of": "Mean {name} ({value:.3f})",
        "note_band": "shaded: {ci:.0f}% null band",
        "note_mean": "dotted: null mean",
        "not_tested": "Not tested (too few tokens/documents)",
        "skipped": "Not tested (too few tokens)",
        "year_midpoint": "Year (midpoint between window centres)",
        "tokens": "Tokens",
        "tokens_before": "Tokens before $b$: [$b-L$, $b$)",
        "tokens_after": "Tokens from $b$: [$b$, $b+L$)",
        "docs_before": "Documents before $b$",
        "docs_after": "Documents from $b$",
        "docs_per_side": "Documents per side",
        "n_min": "$n_{{min}}$ = {n}",
        "d_min": "$d_{{min}}$ = {n}",
        "effective_n": "Effective $n$ = $n_1 n_2 / (n_1+n_2)$",
        "effective_n_short": "Effective $n$",
        "tokens_in_window": "Tokens in window",
        "overview_title": "${keyword}$: JSD and PRT vs. permutation null",
        "prt_title": "PRT vs. permutation null — ${keyword}$",
        "jsd_title": "JSD vs. permutation null — ${keyword}$",
        "prt_multi_title": "PRT vs. permutation null",
        "sim_multi_title": "Similarity of ${target}$ to keywords",
        "sim_pair_title": "${target}$ and ${keyword}$: similarity vs. permutation null",
        "dist_title": "Cluster distributions around the boundary year",
        "clusters_title": "Usage clusters for \"{keyword}\" (n = {n})",
        "by_time_bin": "{keyword}: by time bin",
        "usage_title": "Word usage of \"{keyword}\" over time",
        "before_window": "Before $b$: [$b-L$, $b$)",
        "after_window": "From $b$: [$b$, $b+L$)",
        "n_suffix": " (n = {n})",
        "b_eq": "$b$ = {b}",
        "L_eq": "$L$ = {L}",
        "jsd_eq": "JSD = {v:.3f}",
        "null_mean_eq": "null mean = {v:.3f}",
        "p_eq": "$p$ = {v:.3f}",
        "share_tokens": "Share of tokens",
        "share_divergence": "Share of divergence",
        "grew": "cluster share rises (from $b$ > before $b$)",
        "shrank": "cluster share falls (from $b$ < before $b$)",
        "term_freq": "Term frequency",
        "term_freq_title": "Term frequency of {word} per time bin (total = {total})",
        "rel_term_freq": "Relative term frequency",
        "rel_term_freq_title": "Relative term frequency of {word} (total = {total})",
        "docs_with_word": "Documents containing the word",
        "docs_with_word_pct": "Documents containing the word (%)",
        "doc_freq_title": "Document frequency of {word} (total = {total})",
    },
}


def _t(key, lang="de", **kw):
    """Label `key` in language `lang`; **kw fills the {placeholders}."""
    try:
        text = LABELS[lang][key]
    except KeyError:
        raise KeyError(f"No label '{key}' for language '{lang}' "
                       f"(available languages: {list(LABELS)}).")
    return text.format(**kw)


def _title(first, params, note=None):
    """Two-line title: first line, then the parameters (and an optional note)."""
    return f"{first}\n({params}" + (f"; {note}" if note else "") + ")"


# ---------------------------------------------------------------------------
# Text sizes
# ---------------------------------------------------------------------------
# Sizes are chosen for figures about 12 inches wide that are printed at text
# width on A4 (about 6.3 inches): on paper they come out at roughly half the
# size, i.e. 8 pt for labels. FONT_SCALE scales everything at once.

FONT_SCALE = 0.85


def _rc():
    s = FONT_SCALE
    return {
        "font.size": 16 * s,
        "axes.labelsize": 16 * s,
        "axes.titlesize": 16 * s,
        "xtick.labelsize": 14 * s,
        "ytick.labelsize": 14 * s,
        "legend.fontsize": 13 * s,
        "legend.title_fontsize": 13 * s,
    }


def _styled(func):
    """Run a plotting function with the text sizes above (rcParams are
    restored afterwards, so other figures are not affected)."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        with plt.rc_context(_rc()):
            return func(*args, **kwargs)
    return wrapper


# ---------------------------------------------------------------------------
# Helpers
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
    """Reindex a result dataframe onto the full grid of boundary years, so
    skipped years become NaN rows and lines/bands break at the gaps."""
    return (df.set_index("year")
              .reindex(pd.Index(years, name="year"))
              .reset_index())


def _param(name, given, *dfs):
    """Explicit value if given, else the first stored value in the tables
    (constant columns such as window_years, min_tokens, min_docs)."""
    if given is not None:
        return given
    for d in dfs:
        if name in d.columns and d[name].notna().any():
            return int(d[name].dropna().iloc[0])
    return None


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
        for ext in ["pdf"]:
            path = out_dir / f"{stem}.{ext}"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            print(f"Saved plot: {path}")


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

# ---------------------------------------------------------------------------
# Corpus stats
# ---------------------------------------------------------------------------

@_styled
def plot_decade_category_stats(stats, category_col="genre", out_dir=None,
                               category_label="Genre", legend_label="Genrebezeichnung LMEMT", figsize=(12, 10),
                               lang="de"):
    """
    Grouped bar charts of n_documents and n_tokens per decade, split by
    category, with an overlaid line for the total across categories.

    category_label: text for the legend title and the plot titles
                    (default: the column name).
    """
    T = partial(_t, lang=lang)
    category = category_label or category_col

    docs_pivot = stats.pivot(index="decade", columns=category_col,
                             values="n_documents").fillna(0)
    tokens_pivot = stats.pivot(index="decade", columns=category_col,
                               values="n_tokens").fillna(0)
    docs_total = docs_pivot.sum(axis=1)
    tokens_total = tokens_pivot.sum(axis=1)

    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)

    for ax, pivot, total, title_key, ylabel_key in (
        (axes[0], docs_pivot, docs_total, "docs_by_category_title", "n_documents"),
        (axes[1], tokens_pivot, tokens_total, "tokens_by_category_title", "n_tokens"),
    ):
        pivot.plot(kind="bar", ax=ax)
        ax.plot(range(len(total)), total.values, color="black", marker="o",
                linewidth=2, label=T("total"))
        ax.set_title(T(title_key, category=category))
        ax.set_ylabel(T(ylabel_key))
        ax.set_xlabel("")        # pandas would otherwise write the index name
        ax.legend(title=legend_label, bbox_to_anchor=(1.02, 1), loc="upper left")

    axes[1].set_xlabel(T("decade"))

    plt.tight_layout()
    _save_fig(fig, out_dir, "decade_category_stats")
    plt.show()

# ---------------------------------------------------------------------------
# JSD and PRT: overview with counts
# ---------------------------------------------------------------------------

def _plot_metric_panel(ax, df, value_col, ylabel, label, ci,
                       color, null_color, skip_color, mean_col=None,
                       lang="de"):
    """One panel 'observed value vs. null distribution' (JSD and PRT)."""
    T = partial(_t, lang=lang)
    x = df["year"]

    ax.fill_between(x, df["null_low"], df["null_high"], alpha=0.1,
                    color=color, label=T("null_band", ci=ci))
    ax.plot(x, df["null_mean"], "--", color=color, linewidth=1.0, alpha=0.9,
            label=T("null_mean"))
    ax.plot(x, df[value_col], "o-", color=color, linewidth=1.5,
            markersize=4, label=label)

    # Mean of the observed curve: stored column if present, else computed.
    if mean_col is not None and mean_col in df.columns \
            and df[mean_col].notna().any():
        mean_val = float(df[mean_col].dropna().iloc[0])
    else:
        mean_val = float(df[value_col].mean())
    ax.axhline(mean_val, color=color, linestyle="-.", linewidth=1.0,
               alpha=0.8, label=T("mean_of", name=label, value=mean_val))

    # Boundary years without a result (too few tokens or documents).
    # missing = df.loc[df[value_col].isna(), "year"]
    # for i, b in enumerate(missing):
    #     ax.axvspan(b - 0.5, b + 0.5, color=skip_color, alpha=0.12, linewidth=0,
    #                label=T("not_tested") if i == 0 else None)

    ax.set_ylabel(ylabel)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)
    ax.legend()


def _plot_counts_panel(ax, d, min_tokens=None, min_docs=None, show_docs=True,
                       before_color="#c8553d", after_color="#2c7bb6",
                       min_color="#888888", lang="de"):
    """
    Tokens before and after each boundary year b (solid lines, left axis) and,
    optionally, documents before and after (dashed lines, right axis).
    Colour = side of the boundary, line style = tokens vs. documents.
    The tables must be on the year grid, so lines break at gaps.
    """
    T = partial(_t, lang=lang)
    ax.plot(d["year"], d["n_tokens_from"], "-", color=before_color,
            linewidth=1.5, label=T("tokens_before"))
    ax.plot(d["year"], d["n_tokens_to"], "-", color=after_color,
            linewidth=1.5, label=T("tokens_after"))
    if min_tokens is not None:
        ax.axhline(min_tokens, color=min_color, linestyle="--", linewidth=0.9,
                   label=T("n_min", n=min_tokens))
    ax.set_ylim(bottom=0)
    ax.set_ylabel(T("tokens"))
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    handles, labels = ax.get_legend_handles_labels()
    if show_docs and {"n_docs_from", "n_docs_to"} <= set(d.columns):
        ax2 = ax.twinx()
        ax2.plot(d["year"], d["n_docs_from"], "--", color=before_color,
                 linewidth=1.2, label=T("docs_before"))
        ax2.plot(d["year"], d["n_docs_to"], "--", color=after_color,
                 linewidth=1.2, label=T("docs_after"))
        if min_docs is not None:
            ax2.axhline(min_docs, color=min_color, linestyle="-.",
                        linewidth=0.9, label=T("d_min", n=min_docs))
        ax2.set_ylim(bottom=0)
        ax2.set_ylabel(T("docs_per_side"))
        h2, l2 = ax2.get_legend_handles_labels()
        handles, labels = handles + h2, labels + l2
    ax.legend(handles, labels, loc="upper left", ncol=2)


@_styled
def plot_jsd_prt_overview(
    jsd_df: pd.DataFrame,
    prt_df: pd.DataFrame,
    keyword: str,
    out_dir: Path,
    window_years: int | None = None,    # L; normally read from the tables
    step_years: int = 1,
    ci: float = 95.0,
    min_tokens: int | None = None,      # normally read from the tables
    min_docs: int | None = None,
    show_docs: bool = True,
    figsize: Tuple[float, float] = (12, 10),
    jsd_color: str = "#2c7bb6",
    prt_color: str = "#c8553d",
    null_color: str = "#888888",
    skip_color: str = "#c8553d",
    lang: str = "de",
) -> None:
    """
    Three panels sharing the x axis (boundary year b):
        1. JSD vs. the null band
        2. PRT vs. the null band
        3. Tokens before and from b (two lines, left axis) and, if show_docs,
           documents before and from b (dashed, right axis)

    Windows: [b - L, b) and [b, b + L). Token and document counts come from
    the PRT table (JSD as fallback), as both analyses use the same tokens.
    """
    T = partial(_t, lang=lang)
    needed = {"year", "null_mean", "null_low", "null_high",
              "n_tokens_from", "n_tokens_to"}
    for name, df, col in (("jsd_df", jsd_df, "jsd"), ("prt_df", prt_df, "prt")):
        missing_cols = (needed | {col}) - set(df.columns)
        if missing_cols:
            raise ValueError(f"{name} is missing columns: {sorted(missing_cols)}")

    # L: explicit value, else the stored value (either column name).
    L = window_years
    if L is None:
        L = (_param("window_years", None, prt_df, jsd_df)
             or _param("window_years", None, prt_df, jsd_df))
    if L is None:
        raise ValueError("window_years not given and not stored in the tables.")
    min_tokens = _param("min_tokens", min_tokens, prt_df, jsd_df)
    min_docs   = _param("min_docs",   min_docs,   prt_df, jsd_df)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lo = int(min(jsd_df["year"].min(), prt_df["year"].min()))
    hi = int(max(jsd_df["year"].max(), prt_df["year"].max()))
    years = np.arange(lo, hi + 1, step_years)

    # Untested years lose their statistic; the counts stay.
    jsd = _on_year_grid(_mask_untested(jsd_df, "jsd"), years)
    prt = _on_year_grid(_mask_untested(prt_df, "prt"), years)

    count_cols = ["n_tokens_from", "n_tokens_to", "n_docs_from", "n_docs_to"]
    cnt = (prt.set_index("year")[[c for c in count_cols if c in prt.columns]]
              .combine_first(jsd.set_index("year")[[c for c in count_cols
                                                    if c in jsd.columns]])
              .reset_index())

    fig, (ax_j, ax_p, ax_n) = plt.subplots(
        3, 1, figsize=figsize,
        gridspec_kw={"height_ratios": [3, 3, 1.8]}, sharex=True)

    _plot_metric_panel(ax_j, jsd, "jsd", T("jsd"), "JSD", ci,
                       jsd_color, null_color, skip_color,
                       mean_col="mean_jsd", lang=lang)
    _plot_metric_panel(ax_p, prt, "prt", T("prt"), "PRT", ci,
                       prt_color, null_color, skip_color,
                       mean_col="mean_prt", lang=lang)
    ax_j.set_title(_title(T("overview_title", keyword=keyword),
                          T("params", L=L, s=step_years)), pad=12)

    _plot_counts_panel(ax_n, cnt, min_tokens=min_tokens, min_docs=min_docs,
                       show_docs=show_docs, lang=lang)
    ax_n.set_xlabel(T("boundary_year"))

    plt.tight_layout()
    stem = f"{keyword}_jsd_prt_overview_L{L}_s{step_years}"
    _save_fig(fig, out_dir, stem)
    plt.show()


# ---------------------------------------------------------------------------
# JSD distributions
# ---------------------------------------------------------------------------

#@_styled
# def plot_jsd_distributions(
#     tbl: pd.DataFrame,
#     jsd_df: pd.DataFrame,
#     year: int,
#     keyword: str | None = None,
#     out_dir: Path | None = None,
#     window_years: int | None = None,
#     figsize: Tuple[float, float] = (12, 7),
#     before_color: str = "#c8553d",
#     after_color: str = "#2c7bb6",
#     cluster_names: List[str] | None = None,
#     lang: str = "de",
# ) -> pd.DataFrame:
#     """
#     Compare the cluster distributions before and after one boundary year.

#     Top panel:    grouped bars, share of tokens per cluster before
#                   [b - L, b) and from [b, b + L).
#     Bottom panel: each cluster's share of the total divergence, coloured by
#                   the direction of the change (after colour = the cluster
#                   grew, before colour = it shrank).

#     tbl is the per-cluster table from jsd_distribution_table. Returns it with
#     an added 'cluster_name' column.
#     """
#     T = partial(_t, lang=lang)
#     tbl = tbl.copy()
#     names = _normalise_names(cluster_names)
#     tbl["cluster_name"] = [_cluster_display(c, names) for c in tbl["cluster"]]
#     row = jsd_df.loc[jsd_df["year"] == year].iloc[0]

#     x = np.arange(len(tbl))
#     width = 0.38

#     fig, (ax, ax_c) = plt.subplots(
#         2, 1, figsize=figsize,
#         gridspec_kw={"height_ratios": [3, 2]}, sharex=True)

#     # ---- Top: before / after distributions ------------------------------
#     before_lbl, after_lbl = T("before_window"), T("after_window")
#     if "n_tokens_from" in row.index:
#         before_lbl += T("n_suffix", n=int(row["n_tokens_from"]))
#         after_lbl  += T("n_suffix", n=int(row["n_tokens_to"]))

#     ax.bar(x - width / 2, tbl["before"], width, color=before_color,
#            alpha=0.8, label=before_lbl)
#     ax.bar(x + width / 2, tbl["after"], width, color=after_color,
#            alpha=0.8, label=after_lbl)

#     # Title with the summary numbers, when the columns are available.
    
#     parts = [T("L_eq", L=window_years)]
#     if "jsd" in row.index:
#         parts.append(T("jsd_eq", v=row["jsd"]))
#     # if "null_mean" in row.index:
#     #     parts.append(T("null_mean_eq", v=row["null_mean"]))
#     if "p_value" in row.index:
#         parts.append(T("p_eq", v=row["p_value"]))
#     first = T("dist_title", year=str(year))
#     if keyword:
#         first = f"${keyword}$: {first}"
#     ax.set_title(f"{first} ({', '.join(parts)})", pad=12)
#     # ax.set_title(first)

#     ax.set_ylabel(T("share_tokens"))
#     ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
#     ax.grid(axis="y", linestyle="--", alpha=0.4)
#     ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)
#     ax.legend()

#     # ---- Bottom: contribution to the divergence -------------------------
#     colors = np.where(tbl["change"] >= 0, after_color, before_color)
#     ax_c.bar(x, tbl["contribution"], width=0.6, color=colors, alpha=0.8)

#     # Label the change (in percentage points) on the largest contributors.
#     for xi, (contrib, chg) in enumerate(zip(tbl["contribution"], tbl["change"])):
#         if contrib >= 0.5 * tbl["contribution"].max():
#             ax_c.annotate(f"{chg * 100:+.1f} {T('pp')}", (xi, contrib),
#                           ha="center", va="bottom", fontsize="small",
#                           xytext=(0, 2), textcoords="offset points")

#     ax_c.set_ylabel(T("share_divergence"))
#     ax_c.set_xlabel(T("cluster"))
#     ax_c.set_xticks(x)
#     # Rotate only when names are present, since they are longer than numbers.
#     ax_c.set_xticklabels(tbl["cluster_name"],
#                          rotation=30 if names else 0,
#                          ha="right" if names else "center")
#     ax_c.set_ylim(0, tbl["contribution"].max() * 1.2)
#     ax_c.grid(axis="y", linestyle="--", alpha=0.4)
#     ax_c.legend(handles=[Patch(color=after_color, alpha=0.8, label=T("grew")),
#                          Patch(color=before_color, alpha=0.8, label=T("shrank"))])

#     plt.tight_layout()
#     stem = f"{keyword + '_' if keyword else ''}jsd_distributions_{year}"
#     _save_fig(fig, out_dir, stem)
#     plt.show()
#     return tbl

@_styled
def plot_jsd_distributions(
    tbl: pd.DataFrame,
    jsd_df: pd.DataFrame,
    year: int,
    keyword: str | None = None,
    out_dir: Path | None = None,
    window_years: int | None = None,
    figsize: Tuple[float, float] = (12, 7),
    before_color: str = "#c8553d",
    after_color: str = "#2c7bb6",
    cluster_names: List[str] | None = None,
    bar_value: str = "contribution",    # "contribution" | "change"
    lang: str = "de",
) -> pd.DataFrame:
    """
    Compare the cluster distributions before and after one boundary year.

    Top panel:    grouped bars, share of tokens per cluster before
                  [b - L, b) and from [b, b + L).
    Bottom panel: bars from a central zero line; clusters that grow point
                  up, clusters that shrink point down. The bar height is
                    "contribution": the cluster's share of the divergence,
                                    signed by the direction of its change
                    "change":       the change of its token share in
                                    percentage points

    tbl is the per-cluster table from jsd_distribution_table. Returns it with
    an added 'cluster_name' column.
    """
    if bar_value not in ("contribution", "change"):
        raise ValueError("bar_value must be 'contribution' or 'change'.")
    T = partial(_t, lang=lang)
    tbl = tbl.copy()
    names = _normalise_names(cluster_names)
    tbl["cluster_name"] = [_cluster_display(c, names) for c in tbl["cluster"]]
    row = jsd_df.loc[jsd_df["year"] == year].iloc[0]

    x = np.arange(len(tbl))
    width = 0.38

    fig, (ax, ax_c) = plt.subplots(
        2, 1, figsize=figsize,
        gridspec_kw={"height_ratios": [3, 2]}, sharex=True)

    # ---- Top: before / after distributions ------------------------------
    before_lbl, after_lbl = T("before_window"), T("after_window")
    if "n_tokens_from" in row.index:
        before_lbl += T("n_suffix", n=int(row["n_tokens_from"]))
        after_lbl  += T("n_suffix", n=int(row["n_tokens_to"]))

    ax.bar(x - width / 2, tbl["before"], width, color=before_color,
           alpha=0.8, label=before_lbl)
    ax.bar(x + width / 2, tbl["after"], width, color=after_color,
           alpha=0.8, label=after_lbl)

    # Title with the summary numbers, when the columns are available.
    parts = [T("L_eq", L=window_years)]
    if "jsd" in row.index:
        parts.append(T("jsd_eq", v=row["jsd"]))
    if "p_value" in row.index:
        parts.append(T("p_eq", v=row["p_value"]))
    first = T("dist_title", year=str(year))
    if keyword:
        first = f"${keyword}$: {first}"
    ax.set_title(f"{first} ({', '.join(parts)})", pad=12)

    ax.set_ylabel(T("share_tokens"))
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)
    ax.legend()

    # ---- Bottom: diverging bars around a central line -------------------
    grew = (tbl["change"] >= 0).to_numpy()
    if bar_value == "contribution":
        vals = np.where(grew, tbl["contribution"], -tbl["contribution"])
        ylabel = T("share_divergence")
    else:
        vals = (tbl["change"] * 100).to_numpy()          # percentage points
        ylabel = T("change_pp")

    ax_c.bar(x, vals, width=0.6, alpha=0.8,
             color=np.where(grew, after_color, before_color))
    ax_c.axhline(0, color="black", linewidth=1.0)

    # Label the largest bars with the other quantity (pp or share).
    big = np.abs(vals) >= 0.5 * np.abs(vals).max()
    for xi, v, chg, contrib in zip(x, vals, tbl["change"], tbl["contribution"]):
        if not big[xi]:
            continue
        text = (f"{chg * 100:+.1f} {T('pp')}" if bar_value == "contribution"
                else f"{contrib:.0%}")
        ax_c.annotate(text, (xi, v), ha="center", fontsize="small",
                      va="bottom" if v >= 0 else "top",
                      xytext=(0, 3 if v >= 0 else -3),
                      textcoords="offset points")

    # Axis limits: room for the labels; zero stays inside the axes.
    lo, hi = min(vals.min(), 0), max(vals.max(), 0)
    pad = 0.2 * ((hi - lo) or 1)
    ax_c.set_ylim(lo - pad if lo < 0 else 0, hi + pad if hi > 0 else 0)

    ax_c.set_ylabel(ylabel)
    ax_c.set_xlabel(T("cluster"))
    ax_c.set_xticks(x)
    # Rotate only when names are present, since they are longer than numbers.
    ax_c.set_xticklabels(tbl["cluster_name"],
                         rotation=30 if names else 0,
                         ha="right" if names else "center")
    ax_c.grid(axis="y", linestyle="--", alpha=0.4)
    ax_c.legend(handles=[Patch(color=after_color, alpha=0.8, label=T("grew")),
                         Patch(color=before_color, alpha=0.8, label=T("shrank"))])

    plt.tight_layout()
    stem = f"{keyword + '_' if keyword else ''}jsd_distributions_{year}"
    _save_fig(fig, out_dir, stem)
    plt.show()
    return tbl


# ---------------------------------------------------------------------------
# Keyword similarity
# ---------------------------------------------------------------------------

@_styled
def plot_target_vs_keywords(
    results: Dict[str, pd.DataFrame],
    target_word: str,
    out_dir: Path,
    window_years: int | None = None,
    step_years: int | None = None,
    min_tokens: int | None = None,
    ci: float = 95.0,
    null: str = "band",            # "band" | "mean" | "none"
    figsize: Tuple[float, float] = (12, 7.5),
    lang: str = "de",
) -> None:
    """
    Similarity of target_word to each keyword (one line per keyword) with its
    permutation baseline, and token counts underneath.

    results: dict keyword -> DataFrame from compute_all_similarities_permutation().
    null:    "band" draws null_low..null_high in the keyword's colour plus a
             dotted null mean; "mean" only the dotted null mean; "none" none.
    """
    if not results:
        raise ValueError("results is empty.")
    if null not in ("band", "mean", "none"):
        raise ValueError("null must be 'band', 'mean' or 'none'.")
    T = partial(_t, lang=lang)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prm = _read_params(
        results, ("window_years", "step_years", "ci", "min_tokens"),
        dict(window_years=window_years, step_years=step_years, ci=ci,
             min_tokens=min_tokens))
    w, step = int(prm["window_years"]), int(prm["step_years"])
    ci, min_tokens = float(prm["ci"]), int(prm["min_tokens"])

    keywords = list(results.keys())
    cmap = plt.get_cmap("tab10" if len(keywords) <= 10 else "tab20")
    color = {kw: cmap(i % cmap.N) for i, kw in enumerate(keywords)}

    def with_gaps(df: pd.DataFrame) -> pd.DataFrame:
        # Skipped windows become NaN rows, so lines and bands break at gaps.
        grid = np.arange(int(df["center"].min()),
                         int(df["center"].max()) + 1, step)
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
            ax.fill_between(d["center"], d["null_low"], d["null_high"],
                            color=color[kw], alpha=0.15, linewidth=0)
        if null in ("band", "mean"):
            ax.plot(d["center"], d["null_mean"], ":", color=color[kw],
                    linewidth=1.0, alpha=0.9)
        ax.plot(d["center"], d["similarity"], "o-", color=color[kw],
                linewidth=1.5, markersize=3, label=kw)

    note = {"band": T("note_band", ci=ci), "mean": T("note_mean"),
            "none": None}[null]
    ax.set_ylabel(T("cosine_sim"))
    ax.set_title(_title(T("sim_multi_title", target=target_word),
                        T("params", L=w, s=step), note), pad=12)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)
    ax.legend(ncol=2)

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
                 label=T("n_min", n=min_tokens))
    ax_n.set_ylabel(T("tokens_in_window"))
    ax_n.set_xlabel(T("centre_year"))
    ax_n.grid(axis="y", linestyle="--", alpha=0.4)
    ax_n.legend(ncol=3)

    plt.tight_layout()
    _save_fig(fig, out_dir, f"sim_{target_word}_vs_keywords_L{w}_s{step}")
    plt.show()


@_styled
def plot_similarity_with_null(
    df: pd.DataFrame,
    target_word: str,
    keyword: str,
    out_dir: Path,
    window_years: int,
    step_years: int,
    min_tokens: int,
    ci: float,
    figsize: Tuple[float, float] = (12, 7.5),
    color: str = "#2c7bb6",
    null_color: str = "#2c7bb6",
    target_color: str = "#7b3294",
    keyword_color: str = "#1b9e77",
    skip_color: str = "#c8553d",
    lang: str = "de",
) -> None:
    """
    Two panels sharing the window-centre axis:
      top:    similarity vs. permutation baseline (null mean and band)
      bottom: tokens of each word in the window, with min_tokens
    """
    T = partial(_t, lang=lang)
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
        gridspec_kw={"height_ratios": [3, 1.3]}, sharex=True)

    ax.fill_between(x, d["null_low"], d["null_high"], alpha=0.2,
                    color=null_color, label=T("null_band", ci=ci))
    ax.plot(x, d["null_mean"], "--", color=null_color, linewidth=1.0,
            label=T("null_mean"))
    ax.plot(x, d["similarity"], "o-", color=color, linewidth=1.5,
            markersize=4, label=T("similarity"))
    ax.set_ylabel(T("cosine_sim"))
    ax.set_title(_title(T("sim_pair_title", target=target_word, keyword=keyword),
                        T("params", L=window_years, s=step_years)), pad=12)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)
    ax.legend()

    ax_n.plot(x, d["n_tokens_target"], "-", color=target_color,
              linewidth=1.5, label=target_word)
    ax_n.plot(x, d["n_tokens_keyword"], "-", color=keyword_color,
              linewidth=1.5, label=keyword)
    ax_n.axhline(min_tokens, color=skip_color, linewidth=0.8, linestyle="--",
                 label=T("n_min", n=min_tokens))
    ax_n.set_ylabel(T("tokens_in_window"))
    ax_n.set_xlabel(T("centre_year"))
    ax_n.grid(axis="y", linestyle="--", alpha=0.4)
    ax_n.legend()

    plt.tight_layout()
    stem = (f"sim_{target_word}_vs_{keyword}"
            f"_w{window_years}_s{step_years}_permutation")
    _save_fig(fig, out_dir, stem)
    plt.show()


# ---------------------------------------------------------------------------
# Older single-keyword plots (JSD, PRT)
# ---------------------------------------------------------------------------

@_styled
def _plot_prt_with_null(
    df: pd.DataFrame,
    side_counts: pd.DataFrame,
    keyword: str,
    out_dir: Path,
    window_years: int,
    step_years: int,
    min_tokens: int,
    ci: float,
    tokens_view: str = "effective",   # "effective" | "sides" | "both"
    log_tokens: bool = False,
    figsize: Tuple[float, float] = (12, 7.5),
    color: str = "#2c7bb6",
    null_color: str = "#888888",
    before_color: str = "#7b3294",
    after_color: str = "#1b9e77",
    eff_color: str = "#3a3a5a",
    skip_color: str = "#c8553d",
    lang: str = "de",
) -> None:
    """
    Two-panel plot sharing the boundary-year x axis.

    Top:    observed PRT vs. permutation null band.
    Bottom: sample size behind each point: effective n = n1*n2/(n1+n2)
            (tokens_view="effective"), the tokens on each side ("sides"), or both.
    Boundary years skipped for too few tokens are shaded in both panels.
    """
    if tokens_view not in ("effective", "sides", "both"):
        raise ValueError("tokens_view must be 'effective', 'sides' or 'both'.")
    T = partial(_t, lang=lang)

    out_dir = Path(out_dir)
    w = window_years        # width of each side of the boundary (L)
    x = df["year"]

    fig, (ax, ax_n) = plt.subplots(
        2, 1, figsize=figsize,
        gridspec_kw={"height_ratios": [3, 1.3]}, sharex=True)

    # ---- Top panel: PRT with null band ---------------------------------
    ax.fill_between(x, df["null_low"], df["null_high"], alpha=0.2,
                    color=color, label=T("null_band", ci=ci))
    ax.plot(x, df["null_mean"], "--", color=null_color, linewidth=1.0,
            label=T("null_mean"))
    ax.plot(x, df["prt"], "o-", color=color, linewidth=1.5, markersize=4,
            label="PRT")

    ax.set_ylabel(T("prt"))
    ax.set_title(_title(T("prt_title", keyword=keyword),
                        T("params", L=w, s=step_years)), pad=12)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)

    # ---- Bottom panel: sample size behind each point -------------------
    sc = side_counts.sort_values("year").copy()
    denom = sc["n_before"] + sc["n_after"]
    sc["n_eff"] = np.where(denom > 0,
                           sc["n_before"] * sc["n_after"] / denom, 0.0)

    if tokens_view in ("sides", "both"):
        lw    = 1.5 if tokens_view == "sides" else 0.8
        alpha = 1.0 if tokens_view == "sides" else 0.6
        ax_n.plot(sc["year"], sc["n_before"], "-", color=before_color,
                  linewidth=lw, alpha=alpha, label=T("tokens_before"))
        ax_n.plot(sc["year"], sc["n_after"], "-", color=after_color,
                  linewidth=lw, alpha=alpha, label=T("tokens_after"))
        # min_tokens is a per-side rule, so it belongs next to the side lines.
        ax_n.axhline(y=min_tokens, color=skip_color, linewidth=0.8,
                     linestyle="--", label=T("n_min", n=min_tokens))

    if tokens_view in ("effective", "both"):
        ax_n.fill_between(sc["year"], sc["n_eff"], alpha=0.12, color=eff_color)
        ax_n.plot(sc["year"], sc["n_eff"], "-", color=eff_color,
                  linewidth=1.5, label=T("effective_n"))

    # Shade boundary years that were skipped, in both panels.
    skipped = sc[(sc["n_before"] < min_tokens) | (sc["n_after"] < min_tokens)]
    for i, b in enumerate(skipped["year"]):
        for a in (ax, ax_n):
            a.axvspan(b - step_years / 2, b + step_years / 2,
                      color=skip_color, alpha=0.12, linewidth=0,
                      label=T("skipped") if (i == 0 and a is ax_n) else None)

    if log_tokens:
        ax_n.set_yscale("log")
    else:
        ax_n.set_ylim(bottom=0)

    ax_n.set_xlabel(T("boundary_year"))
    ax_n.set_ylabel(T("effective_n_short") if tokens_view == "effective"
                    else T("tokens"))
    ax_n.grid(axis="y", linestyle="--", alpha=0.4)

    ax.legend()
    ax_n.legend(loc="upper left", ncol=2 if tokens_view != "effective" else 1)
    plt.tight_layout()
    _save_fig(fig, out_dir, f"{keyword}_prt_permutation_h{w}_s{step_years}")
    plt.show()


@_styled
def _plot_jsd_with_null(
    df: pd.DataFrame,
    keyword: str,
    out_dir: Path,
    window_years: int,
    step_years: int,
    ci: float,
    figsize: Tuple[float, float] = (12, 5),
    color: str = "#2c7bb6",
    null_color: str = "#888888",
    lang: str = "de",
) -> None:
    """
    Observed JSD as a curve over time with the permutation null band.
    X axis is the boundary year if the dataframe has a 'year' column,
    otherwise the midpoint between the two window centres.
    """
    T = partial(_t, lang=lang)
    out_dir = Path(out_dir)

    if "year" in df.columns:
        x = df["year"]
        xlabel = T("boundary_year")
    else:
        x = (df["center_from"] + df["center_to"]) / 2
        xlabel = T("year_midpoint")

    fig, ax = plt.subplots(figsize=figsize)

    ax.fill_between(x, df["null_low"], df["null_high"], alpha=0.2,
                    color=color, label=T("null_band", ci=ci))
    ax.plot(x, df["null_mean"], "--", color=null_color, linewidth=1.0,
            label=T("null_mean"))
    ax.plot(x, df["jsd"], "o-", color=color, linewidth=1.5, markersize=4,
            label="JSD")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(T("jsd"))
    ax.set_title(_title(T("jsd_title", keyword=keyword),
                        T("params", L=window_years, s=step_years)), pad=12)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)
    ax.legend()
    plt.tight_layout()
    _save_fig(fig, out_dir, f"{keyword}_jsd_permutation_w{window_years}_s{step_years}")
    plt.show()


@_styled
def plot_prt_multi_keywords(
    results: Dict[str, pd.DataFrame],
    out_dir: Path,
    null: str = "band",            # "band" | "mean" | "none"
    log_tokens: bool = False,
    figsize: Tuple[float, float] = (12, 7.5),
    window_years: int | None = None,
    step_years: int | None = None,
    ci: float | None = None,
    min_tokens: int | None = None,
    lang: str = "de",
) -> None:
    """
    Observed PRT per boundary year for several keywords in one figure, each
    with its own permutation null, and the effective sample size underneath.

    results: dict keyword -> DataFrame from prt_boundary_permutation().
    null:    "band" draws null_low..null_high in the keyword's colour plus a
             dotted null mean; "mean" only the dotted null mean; "none" none.
    """
    if not results:
        raise ValueError("results is empty.")
    if null not in ("band", "mean", "none"):
        raise ValueError("null must be 'band', 'mean' or 'none'.")
    T = partial(_t, lang=lang)

    prm = _read_params(
        results, ("window_years", "step_years", "ci", "min_tokens"),
        dict(window_years=window_years, step_years=step_years,
             ci=ci, min_tokens=min_tokens))
    w, step = int(prm["window_years"]), int(prm["step_years"])
    ci, min_tokens = float(prm["ci"]), int(prm["min_tokens"])

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    keywords = list(results.keys())
    cmap = plt.get_cmap("tab10" if len(keywords) <= 10 else "tab20")
    color = {kw: cmap(i % cmap.N) for i, kw in enumerate(keywords)}

    def with_gaps(df: pd.DataFrame) -> pd.DataFrame:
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

    note = {"band": T("note_band", ci=ci), "mean": T("note_mean"),
            "none": None}[null]
    ax.set_ylabel(T("prt"))
    ax.set_title(_title(T("prt_multi_title"), T("params", L=w, s=step), note),
                 pad=12)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)
    ax.legend(ncol=2)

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
    ax_n.axhline(y=min_tokens, color="#888888", linewidth=0.8,
                 linestyle="--", label=T("n_min", n=min_tokens))
    ax_n.set_ylabel(T("effective_n_short"))
    ax_n.set_xlabel(T("boundary_year"))
    ax_n.grid(axis="y", linestyle="--", alpha=0.4)
    ax_n.legend(ncol=3)

    plt.tight_layout()
    _save_fig(fig, out_dir, f"prt_multi_keywords_L{w}_s{step}")
    plt.show()


# ---------------------------------------------------------------------------
# Embeddings and clusters
# ---------------------------------------------------------------------------

def plot_vectors(ax, embeddings_2d, keyword, occurrences, strategy_name,
                 lang="de"):
    """Draw the time-bin scatter onto a given axis."""
    T = partial(_t, lang=lang)
    time_bins = rebucket(keyword, occurrences, strategy_name)
    unique_bins = sorted(set(time_bins))
    color_map = dict(zip(unique_bins,
                         plt.cm.viridis(np.linspace(0, 1, len(unique_bins)))))
    time_bins_arr = np.array(time_bins)

    for bin_label in unique_bins:
        mask = time_bins_arr == bin_label
        ax.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1],
                   color=color_map[bin_label], label=bin_label,
                   alpha=0.5, s=15)

    ax.legend(title=T("time_bin"), loc="best")
    ax.set_title(T("by_time_bin", keyword=keyword))


def plot_clusters(ax, embeddings_2d, labels, keyword,
                  cluster_names=None, legend=False, lang="de"):
    """
    Draw the cluster scatter onto a given axis. Returns (scatter, n_clusters).

    cluster_names: list (position = cluster label) or dict {label: name}.
    legend:        if True, draw a legend with one entry per cluster, named
                   '<label>_<name>' (and the outliers), instead of relying
                   on a colorbar. For a named colorbar, use name_colorbar().
    """
    T = partial(_t, lang=lang)
    labels = np.asarray(labels)
    unique_labels = sorted(set(labels))
    cluster_labels = [l for l in unique_labels if l >= 0]
    n_clusters = len(cluster_labels)
    cmap = plt.get_cmap('tab20', n_clusters)
    names = _normalise_names(cluster_names)

    # Outliers first (underneath)
    outlier_mask = labels == -1
    if outlier_mask.any():
        ax.scatter(embeddings_2d[outlier_mask, 0], embeddings_2d[outlier_mask, 1],
                   c='lightgrey', alpha=0.3, s=10, label=T("outliers"))

    # Clusters
    cluster_mask = labels >= 0
    scatter = ax.scatter(
        embeddings_2d[cluster_mask, 0], embeddings_2d[cluster_mask, 1],
        c=labels[cluster_mask], cmap=cmap,
        vmin=-0.5, vmax=n_clusters - 0.5, alpha=0.6, s=20)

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
                                     label=T("outliers")))
        ax.legend(handles=handles, loc='best')
    elif outlier_mask.any():
        ax.legend(loc='best')   # outliers only

    ax.set_title(T("clusters_title", keyword=keyword, n=len(embeddings_2d)))
    return scatter, n_clusters


def name_colorbar(cbar, n_clusters, cluster_names=None):
    """Replace the numeric colorbar ticks with '<label>_<name>'."""
    names = _normalise_names(cluster_names)
    ticks = list(range(n_clusters))
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([_cluster_display(i, names) for i in ticks])


@_styled
def visualize_embeddings_time_clusters(
        embeddings_2d, labels, keyword, occurrences, strategy_name,
        out_dir=None, cluster_names=None, cluster_legend=True,
        figsize=(16, 8), lang="de"):
    T = partial(_t, lang=lang)
    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=figsize, layout='constrained')
    fig.get_layout_engine().set(w_pad=0.2, wspace=0.12)

    plot_vectors(ax_left, embeddings_2d, keyword, occurrences, strategy_name,
                 lang=lang)
    scatter, n_clusters = plot_clusters(
        ax_right, embeddings_2d, labels, keyword,
        cluster_names=cluster_names, legend=cluster_legend, lang=lang)

    # Make both plot boxes square
    for ax in (ax_left, ax_right):
        ax.set_box_aspect(1)

    fig.colorbar(scatter, ax=ax_right, label=T("cluster"),
                 ticks=range(n_clusters), shrink=0.8)

    if out_dir:
        _save_fig(fig, out_dir, f"pca_clusters_{keyword}")
    plt.show()


@_styled
def plot_cluster_distribution(keyword, distributions, out_dir=None,
                              cluster_names=None, alpha=0.8, n_clusters=None,
                              lang="de"):
    """
    distributions: DataFrame (time_bins x clusters), normalized or raw counts.
    cluster_names: list (position = cluster label) or dict {label: name};
                   legend entries read '<label>_<name>'.
    n_clusters:    palette size. Defaults to the number of columns; pass the
                   second return value of plot_clusters if the table holds
                   only a subset of the clusters, so the colours stay identical.
    """
    T = partial(_t, lang=lang)
    fig, ax = plt.subplots(figsize=(12, 6.5))

    bins     = distributions.index.tolist()
    clusters = distributions.columns.tolist()
    x        = np.arange(len(bins))
    names    = _normalise_names(cluster_names)

    # Same label -> colour mapping as plot_clusters (see _cluster_colors).
    n_pal  = n_clusters if n_clusters is not None else len(clusters)
    colors = _cluster_colors(clusters, n_pal)

    bottom = np.zeros(len(bins))
    for i, cluster in enumerate(clusters):
        values = distributions[cluster].values
        ax.bar(x, values, bottom=bottom, color=colors[i], alpha=alpha,
               label=_cluster_display(cluster, names),
               edgecolor='none', width=0.6)
        bottom += values

    ax.set_xticks(x)
    ax.set_xticklabels(bins, rotation=45, ha='right')
    ax.set_xlabel(T("time_bin"))
    ax.set_ylabel(T("proportion") if distributions.values.max() <= 1
                  else T("count"))
    ax.set_title(T("usage_title", keyword=keyword))
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title=T("cluster"))

    plt.tight_layout()
    _save_fig(fig, out_dir, f"{keyword}_cluster_distribution")
    plt.show()


@_styled
def plot_cluster_stack(keyword, distributions, out_dir=None,
                       cluster_names=None, alpha=0.8, n_clusters=None,
                       lang="de"):
    """
    Stack plot of the cluster distributions (time_bins x clusters).
    Each bin is one point; neighbouring bins are joined by straight lines.
    """
    T = partial(_t, lang=lang)
    bins     = distributions.index.tolist()
    clusters = distributions.columns.tolist()
    names    = _normalise_names(cluster_names)
    colors   = _cluster_colors(clusters, n_clusters or len(clusters))
    x        = np.arange(len(bins))

    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.stackplot(x, distributions.T.values, colors=colors, alpha=alpha,
                 labels=[_cluster_display(c, names) for c in clusters])
    ax.set_xticks(x)
    ax.set_xticklabels(bins, rotation=45, ha="right")
    ax.set_xlim(0, len(bins) - 1)
    ax.set_xlabel(T("time_bin"))
    ax.set_ylabel(T("proportion"))
    ax.set_title(T("usage_title", keyword=keyword))
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", title=T("cluster"))
    plt.tight_layout()
    _save_fig(fig, out_dir, f"{keyword}_cluster_stack")
    plt.show()


@_styled
def plot_cluster_stack_rolling(keyword, occurrences, labels, out_dir=None,
                               window_years=20, step_years=1, min_tokens=10,
                               cluster_names=None, alpha=0.8, n_clusters=None,
                               lang="de"):
    """
    Stack plot of the cluster distribution in a rolling window of
    `window_years`, moved forward by `step_years` and plotted at the window
    midpoint. Outliers (label -1) are dropped; windows with fewer than
    min_tokens tokens are left as gaps.
    """
    T = partial(_t, lang=lang)
    labels = np.asarray(labels)
    years  = np.array([extract_year(o[3]) for o in occurrences[keyword]])
    keep   = labels != -1
    years, labels = years[keep], labels[keep]

    clusters, idx = np.unique(labels, return_inverse=True)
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

    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.stackplot(starts + window_years / 2, shares, colors=colors, alpha=alpha,
                 labels=[_cluster_display(c, names) for c in clusters])
    ax.set_xlabel(T("centre_year"))
    ax.set_ylabel(T("proportion"))
    ax.set_title(_title(T("usage_title", keyword=keyword),
                        T("params", L=window_years, s=step_years)), pad=12)
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", title=T("cluster"))
    plt.tight_layout()
    _save_fig(fig, out_dir,
              f"{keyword}_cluster_stack_rolling_w{window_years}_s{step_years}")
    plt.show()


# ---------------------------------------------------------------------------
# Frequencies
# ---------------------------------------------------------------------------

@_styled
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
    lang: str = "de",
):
    """
    Term frequency of `word` per time bin.

    Without doc_df: the plot of token counts.
    With doc_df (from keyword_doc_frequencies): two panels next to each other,
    tokens left and documents right. doc_value chooses the document measure:
    "relative" (percentage of the corpus documents in that decade) or "count".
    """
    if doc_value not in ("relative", "count"):
        raise ValueError("doc_value must be 'relative' or 'count'.")
    T = partial(_t, lang=lang)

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
            doc_label = T("docs_with_word_pct")
        else:
            doc_vals = d["n_docs"].to_numpy(dtype=float)
            doc_label = T("docs_with_word")
        docs_total = d["n_docs"].sum()

    def finish_axis(a):
        a.set_xticks(x)
        a.set_xticklabels(bins, rotation=45, ha="right")
        a.set_xlabel(T("time_bin"))

    if doc_df is None:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        
        ax.bar(x, counts, color=token_color, edgecolor="none")
        ax.set_ylabel(T("term_freq"))
        ax.set_title(T("term_freq_title", word=word, total=total_freq))
        finish_axis(ax)
    else:
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 4))
        # NOTE: this panel plots the raw counts from freq_by_bin but is
        # labelled "relative"; check that freq_by_bin holds relative values.
        ax.bar(x, counts, color=token_color, edgecolor="none")
        ax.set_ylabel(T("rel_term_freq"))
        ax.set_title(T("rel_term_freq_title", word=word, total=total_freq))
        ax2.bar(x, doc_vals, color=doc_color, edgecolor="none")
        ax2.set_ylabel(doc_label)
        ax2.set_title(T("doc_freq_title", word=word, total=docs_total))
        finish_axis(ax)
        finish_axis(ax2)

    plt.tight_layout()
    suffix = "" if doc_df is None else "_docs"
    _save_fig(fig, out_dir, f"freq_by_bin_{word}_{strategy_name}{suffix}")
    plt.show()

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