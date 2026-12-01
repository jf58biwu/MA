from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import rel_entr
from typing import Dict, Optional, Tuple, List

#from src.prototypes import _cosine_rows
# from src.plotting import _plot_jsd_with_null, _plot_prt_with_null, plot_similarity_with_null

from utils import extract_year, get_time_bin
from plotting_new import _cluster_display, _normalise_names, plot_decade_category_stats, _plot_jsd_with_null, _plot_prt_with_null, plot_similarity_with_null

# --------------------------------------------------------------------------
# 0. Stats
# --------------------------------------------------------------------------

def clean_category(category):
    """
    Clean a category label:
    - If it contains 'periodical' or 'periodicals', drop everything after
      (and including) the last underscore.
    - Replace remaining underscores with spaces.
    """
    cat = str(category)
    if "periodical" in cat.lower() and "_" in cat:
        cat = cat.rsplit("_", 1)[0]
    return cat.replace("_", " ")


def compute_decade_category_stats(texts_with_meta_df, strategy, text_col="cleaned_text",
                                   date_col="imprint_date", category_col="category", plot=True, out_dir=None):
    """
    Compute number of documents and number of tokens (whitespace-split words)
    per decade (via get_time_bin) and per category.
    """
    df = texts_with_meta_df.copy()
    df["decade"] = df[date_col].apply(lambda y: get_time_bin(y, strategy))
    df["n_tokens"] = df[text_col].apply(lambda t: len(str(t).split()))
    df[category_col] = df[category_col].apply(clean_category)

    stats = (
        df.groupby(["decade", category_col])
        .agg(n_documents=("n_tokens", "count"), n_tokens=("n_tokens", "sum"))
        .reset_index()
        .sort_values(["decade", category_col])
        .reset_index(drop=True)
    )
    if plot:
        plot_decade_category_stats(stats, category_col=category_col, out_dir=out_dir)

    pivot_decade_category_stats(stats, category_col=category_col, out_dir=out_dir)

    if out_dir is not None:
        stats.to_csv(out_dir / "decade_category_stats.csv", index=False)

    return stats

def pivot_decade_category_stats(stats, category_col="category", out_dir=None):
    """
    Pivot the long-format stats table into two wide tables (categories as rows,
    decades as columns): one for document counts, one for token counts.
    Each table gets an added "Total" row summing across categories.
    """
    docs_table = (
        stats.pivot(index=category_col, columns="decade", values="n_documents")
        .fillna(0)
        .astype(int)
        .sort_index()
    )
    tokens_table = (
        stats.pivot(index=category_col, columns="decade", values="n_tokens")
        .fillna(0)
        .astype(int)
        .sort_index()
    )

    docs_table.loc["Total"] = docs_table.sum(axis=0)
    tokens_table.loc["Total"] = tokens_table.sum(axis=0)

    if out_dir is not None:
        path = out_dir / "decade_category_doc_counts.csv"
        docs_table.to_csv(path)
        print(f"Saved to {path}")
        path = out_dir / "decade_category_token_counts.csv"
        tokens_table.to_csv(path)
        print(f"Saved to {path}")

    return docs_table, tokens_table





# --------------------------------------------------------------------------
# 1. Permutation test
# --------------------------------------------------------------------------

def _jsd_rows(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Row-wise JSD divergence for many row pairs at once."""
    M = (P + Q) / 2
    div = 0.5 * (rel_entr(P, M).sum(axis=1) + rel_entr(Q, M).sum(axis=1)) / np.log(2)
    return np.clip(div, 0.0, None)

def _cosine_rows(m1: np.ndarray, m2: np.ndarray) -> np.ndarray:
    """
    Row-wise cosine similarity between two prototype vectors, or two stacks of them (one vector per row).

    Args:
        m1, m2: arrays of shape (k, dim), or (dim,) for a single pair.
    Returns:
        Array of shape (k,) with one cosine similarity per row pair.
    """
    m1 = np.atleast_2d(m1)
    m2 = np.atleast_2d(m2)
    dot   = np.sum(m1 * m2, axis=1)
    norms = np.linalg.norm(m1, axis=1) * np.linalg.norm(m2, axis=1)
    return dot / norms


def _stat_jsd(S1, n1, S2, n2):
    # S = cluster counts, n = token totals -> distributions -> JSD
    return _jsd_rows(S1 / n1[:, None], S2 / n2[:, None])


def _stat_prt(S1, n1, S2, n2):
    # S = embedding sums, n = token counts -> prototypes -> 1 / cosine
    return 1.0 / _cosine_rows(S1 / n1[:, None], S2 / n2[:, None])


def _doc_permutation_null(S, n, unit_side, stat_fn, n_perm, rng, chunk):
    """
    Null distribution from shuffling documents between 'before' and 'after'.

    S:         (D, F) per-document additive statistics
    n:         (D,)   tokens per document
    unit_side: (D,)   0 = document is in the before window, 1 = after
    Each permutation picks D1 of the D documents (D1 = real number of before
    documents) to play 'before'. Sums for all permutations in a chunk come
    from one matrix product; the 'after' sums are total minus 'before'.
    """
    D = len(n)
    D1 = int((unit_side == 0).sum())
    S_tot, n_tot = S.sum(axis=0), n.sum()

    null = np.empty(n_perm)
    done = 0
    while done < n_perm:
        b = min(chunk, n_perm - done)
        chosen = np.argsort(rng.random((b, D)), axis=1)[:, :D1]
        member = np.zeros((b, D))
        np.put_along_axis(member, chosen, 1.0, axis=1)
        S1 = member @ S
        n1 = member @ n
        null[done:done + b] = stat_fn(S1, n1, S_tot - S1, n_tot - n1)
        done += b
    return null


def _doc_boundary_scan(
    years, doc_code, build_stats, stat_fn, value_name,
    window_years, step_years, corpus_start, corpus_end,
    min_tokens, min_docs, n_perm, ci, perm_chunk, rng, extra_cols=None,
):
    """
    Loop over ALL boundary years in range. Every year gets a row with the
    observed value and the token/document counts (when both sides have at
    least one token). The permutation null is computed only where both
    min_tokens and min_docs are met (tested=True); otherwise the null
    columns and p_value are NaN.
    """
    w = window_years
    lo_ci = (100 - ci) / 2
    hi_ci = 100 - lo_ci
    nan = float("nan")
    stat_keys = ["null_mean", "null_low", "null_high", "null_sd",
                 f"{value_name}_excess", "p_value"]

    rows, side_counts = [], []
    straddling = 0

    for t in range(corpus_start + w, corpus_end - w + 2, step_years):
        # Half-open windows: year t belongs only to the 'after' side.
        idx = np.flatnonzero((years >= t - w) & (years < t + w))
        side = (years[idx] >= t).astype(np.int64)
        n1_tok = int((side == 0).sum())
        n2_tok = len(idx) - n1_tok
        side_counts.append({"year": t, "n_before": n1_tok, "n_after": n2_tok})

        row = {"year": t, value_name: nan, **{k: nan for k in stat_keys},
               "n_tokens_from": n1_tok, "n_tokens_to": n2_tok,
               "n_docs_from": 0, "n_docs_to": 0}
        tokens_ok = n1_tok >= min_tokens and n2_tok >= min_tokens

        # One side empty: no observed value is possible.
        if n1_tok == 0 or n2_tok == 0:
            row.update(tokens_ok=False, docs_ok=False, tested=False)
            rows.append(row)
            continue

        # Unit = (document, side); a document with tokens on both sides of t
        # becomes two units.
        codes = doc_code[idx] * 2 + side
        unit_vals, u = np.unique(codes, return_inverse=True)
        D = len(unit_vals)
        unit_side = unit_vals % 2
        d1 = int((unit_side == 0).sum())
        d2 = D - d1
        docs_ok = d1 >= min_docs and d2 >= min_docs
        straddling = max(straddling, D - len(np.unique(unit_vals // 2)))

        S, n = build_stats(idx, u, D)

        # Observed value from the real before/after split.
        bm = unit_side == 0
        S1, S2 = S[bm].sum(axis=0), S[~bm].sum(axis=0)
        obs = float(stat_fn(S1[None], np.array([n[bm].sum()]),
                            S2[None], np.array([n[~bm].sum()]))[0])
        row.update({value_name: obs, "n_docs_from": d1, "n_docs_to": d2})
        if extra_cols is not None:
            row.update(extra_cols(S1, S2))

        # Null only where both thresholds are met.
        tested = tokens_ok and docs_ok
        if tested:
            null = _doc_permutation_null(S, n, unit_side, stat_fn,
                                         n_perm, rng, perm_chunk)
            null_mean = float(null.mean())
            row.update({
                "null_mean":            null_mean,
                "null_low":             float(np.percentile(null, lo_ci)),
                "null_high":            float(np.percentile(null, hi_ci)),
                "null_sd":              float(np.std(null, ddof=1)),
                f"{value_name}_excess": obs - null_mean,
                "p_value":              float((1 + np.sum(null >= obs)) / (n_perm + 1)),
            })

        row.update(tokens_ok=tokens_ok, docs_ok=docs_ok, tested=tested)
        rows.append(row)

    return rows, side_counts, {"straddling": straddling}


def _report(rows, diag, min_tokens, min_docs, keyword):
    n_tested = sum(r["tested"] for r in rows)
    n_tok = sum(not r["tokens_ok"] for r in rows)
    n_doc = sum(not r["docs_ok"] for r in rows)
    print(f"Boundary years: {len(rows)} total, {n_tested} tested "
          f"({n_tok} with < {min_tokens} tokens on a side, "
          f"{n_doc} with < {min_docs} documents on a side; "
          f"a year can be in both groups)")
    if diag["straddling"] > 0:
        print(f"NOTE: up to {diag['straddling']} document(s) have tokens on both "
              f"sides of a boundary; each side was treated as a separate unit.")
    if n_tested == 0:
        raise ValueError(f"No testable boundary years for '{keyword}'. "
                         f"Lower min_tokens/min_docs or window_years.")


def _add_params(df, window_years, step_years, min_tokens, min_docs, ci, n_perm):
    df["window_years"] = window_years
    df["step_years"]        = step_years
    df["min_tokens"]        = min_tokens
    df["min_docs"]          = min_docs
    df["ci"]                = ci
    df["n_perm"]            = n_perm
    df["shuffle_unit"]      = "document"


# --------------------------------------------------------------------------
# JSD
# --------------------------------------------------------------------------

def jsd_boundary_permutation_docs(
    occurrences: dict,
    labels: np.ndarray,
    keyword: str,
    out_dir: Path,
    window_years: int = 10,
    step_years: int = 1,
    min_tokens: int = 10,
    min_docs: int = 5,
    n_perm: int = 1000,
    ci: float = 95.0,
    corpus_start: int | None = None,
    corpus_end: int | None = None,
    perm_chunk: int = 200,
    seed: int | None = None,
    plot: bool = True,
) -> pd.DataFrame:
    """
    JSD between the cluster distributions in [t - h, t) and [t, t + h) for
    each boundary year t, tested against a permutation null that shuffles
    DOCUMENTS (not tokens) between the two sides.

    min_docs: minimum number of documents required on EACH side. With few
        documents the number of distinct splits is small, so the null (and
        the p-value) is coarse; C(D, D1) distinct splits exist for D
        documents of which D1 are 'before'.

    Output columns as in the token-level version (year, jsd, null_*,
    jsd_excess, p_value, n_tokens_*, before_<c>/after_<c>, mean_jsd, run
    parameters), plus null_sd, n_docs_from and n_docs_to.
    """
    occ_list = occurrences[keyword]
    if len(occ_list) != len(labels):
        raise ValueError("occurrences and labels not parallel.")
    rng = np.random.default_rng(seed)
    w = window_years

    labels   = np.asarray(labels)
    keep     = labels != -1                          # drop outliers up front
    years    = np.array([extract_year(o[3]) for o in occ_list])[keep]
    doc_ids  = np.array([o[2] for o in occ_list], dtype=object)[keep]
    doc_code = pd.factorize(doc_ids)[0].astype(np.int64)

    # Fixed cluster set from the full corpus, as before.
    all_clusters = sorted(set(labels[keep]))
    K = len(all_clusters)
    cluster_idx = {c: i for i, c in enumerate(all_clusters)}
    if K < 2:
        raise ValueError(f"Need at least 2 clusters, found {K}.")
    cl = np.array([cluster_idx[l] for l in labels[keep]], dtype=np.int64)

    if corpus_start is None:
        corpus_start = int(years.min())
    if corpus_end is None:
        corpus_end = int(years.max())

    print(f"\nJSD document-level permutation | Keyword: '{keyword}'")
    print(f"Corpus year range: {corpus_start}–{corpus_end} | "
          f"Half-window: {w}yr | Step: {step_years}yr | Permutations: {n_perm}")

    def build_stats(idx, u, D):
        # Cluster counts per unit: one bincount over (unit, cluster) pairs.
        counts = np.bincount(u * K + cl[idx], minlength=D * K).reshape(D, K)
        counts = counts.astype(np.float64)
        return counts, counts.sum(axis=1)

    def extra_cols(S1, S2):
        p, q = S1 / S1.sum(), S2 / S2.sum()
        return {**{f"before_{c}": float(p[i]) for c, i in cluster_idx.items()},
                **{f"after_{c}":  float(q[i]) for c, i in cluster_idx.items()}}

    rows, _, diag = _doc_boundary_scan(
        years, doc_code, build_stats, _stat_jsd, "jsd",
        w, step_years, corpus_start, corpus_end,
        min_tokens, min_docs, n_perm, ci, perm_chunk, rng, extra_cols)
    _report(rows, diag, min_tokens, min_docs, keyword)

    jsd_df = pd.DataFrame(rows)
    jsd_df["mean_jsd"] = jsd_df.loc[jsd_df["tested"], "jsd"].mean()
    _add_params(jsd_df, w, step_years, min_tokens, min_docs, ci, n_perm)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{keyword}_jsd_boundary_L{w}_s{step_years}.csv"
    jsd_df.to_csv(csv_path, index=False)
    print(f"Saved CSV: {csv_path}")

    if plot:
        _plot_jsd_with_null(df=jsd_df, keyword=keyword, out_dir=out_dir,
                            window_years=w, step_years=step_years, ci=ci)
    return jsd_df


# --------------------------------------------------------------------------
# PRT
# --------------------------------------------------------------------------

def prt_boundary_permutation_docs(
    embeddings: defaultdict,
    occurrences: dict,
    keyword: str,
    out_dir: Path,
    window_years: int = 10,
    step_years: int = 1,
    min_tokens: int = 10,
    min_docs: int = 5,
    n_perm: int = 1000,
    ci: float = 95.0,
   
    perm_chunk: int = 200,
    seed: int | None = None,
    plot: bool = True,
) -> pd.DataFrame:
    """
    PRT (1 / cosine similarity of the before/after prototypes) for each
    boundary year t, tested against a permutation null that shuffles
    DOCUMENTS between [t - h, t) and [t, t + h). See the JSD version for
    min_docs and the output columns.
    """
    emb_list = embeddings[keyword]
    occ_list = occurrences[keyword]
    if len(emb_list) != len(occ_list):
        raise ValueError("embeddings and occurrences not parallel.")
    if len(emb_list) == 0:
        raise ValueError(f"No embeddings found for '{keyword}'.")
    rng = np.random.default_rng(seed)
    w = window_years

    years     = np.array([extract_year(o[3]) for o in occ_list])
    doc_code  = pd.factorize(np.array([o[2] for o in occ_list], dtype=object))[0].astype(np.int64)
    emb_array = np.stack(emb_list).astype(np.float64)   # float64: PRT sits near 1

    
    corpus_start = int(years.min())
   
    corpus_end = int(years.max())

    print(f"\nPRT document-level permutation | Keyword: '{keyword}'")
    print(f"Corpus year range: {corpus_start}–{corpus_end} | "
          f"Half-window: {w}yr | Step: {step_years}yr | Permutations: {n_perm}")

    def build_stats(idx, u, D):
        # Embedding sum per unit: a sparse one-hot (unit x token) matrix
        # times the token embeddings.
        A = sp.csr_matrix((np.ones(len(idx)), (u, np.arange(len(idx)))),
                          shape=(D, len(idx)))
        return A @ emb_array[idx], np.bincount(u, minlength=D).astype(np.float64)

    rows, side_counts, diag = _doc_boundary_scan(
        years, doc_code, build_stats, _stat_prt, "prt",
        w, step_years, corpus_start, corpus_end,
        min_tokens, min_docs, n_perm, ci, perm_chunk, rng)
    _report(rows, diag, min_tokens, min_docs, keyword)

    prt_df = pd.DataFrame(rows)
    prt_df["mean_prt"] = prt_df.loc[prt_df["tested"], "prt"].mean()
    _add_params(prt_df, w, step_years, min_tokens, min_docs, ci, n_perm)

    # PRT = 1/sim is only well-behaved while the similarity stays clearly > 0.
    print(f"Minimum observed cosine similarity: {(1.0 / prt_df['prt']).min():.4f}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{keyword}_prt_boundary_L{w}_s{step_years}.csv"
    prt_df.to_csv(csv_path, index=False)
    print(f"Saved CSV: {csv_path}")

    if plot:
        _plot_prt_with_null(df=prt_df, side_counts=pd.DataFrame(side_counts),
                            keyword=keyword, out_dir=out_dir,
                            window_years=w, step_years=step_years,
                            min_tokens=min_tokens, ci=ci)
    return prt_df


# --------------------------------------------------------------------------
# 2. Score boundary years
# --------------------------------------------------------------------------

def _score_table(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """Add null-relative scores to a result table (rows with a value only)."""
    d = df.dropna(subset=[value_col]).copy()
    obs = d[value_col]

    d["excess"]     = obs - d["null_mean"]     # distance above the null mean
    d["above_band"] = obs - d["null_high"]     # distance above the upper edge

    # Excess in units of the upper half-width of the band. Guard against
    # a zero width (degenerate null) so the score becomes NaN, not inf.
    halfwidth = (d["null_high"] - d["null_mean"]).where(
        lambda s: s > 0)
    d["band_units"] = d["excess"] / halfwidth

    # Standard score, only if null_sd was stored by the permutation run.
    if "null_sd" in d.columns:
        sd = d["null_sd"].where(d["null_sd"] > 0)
        d["z"] = d["excess"] / sd
    return d


def top_boundary_years(
    df: pd.DataFrame,
    value_col: str,
    n: int = 3,
    by: str = "band_units",   # "value" | "excess" | "above_band"
                              # | "band_units" | "z"
    min_separation: int = 0,
    only_above_band: bool = False,
    out_dir = None
) -> pd.DataFrame:
    """
    Rows with the n highest boundary-year scores.

    by:
      "value"       observed value itself
      "excess"      observed - null mean
      "above_band"  observed - upper band edge
      "band_units"  excess / (upper band edge - null mean)   [default]
      "z"           excess / null sd (needs a null_sd column)

    min_separation: minimum distance in years between returned rows. With 0
        you get the literal top n; with e.g. 10 the picks are greedy: take
        the highest, skip boundary years closer than min_separation to one
        already taken, take the next, and so on.
    only_above_band: keep only years whose observed value exceeds the upper
        band edge before ranking.
    """
    d = _score_table(df, value_col)
    rank_col = value_col if by == "value" else by

    if rank_col not in d.columns:
        raise ValueError(
            f"Cannot rank by '{by}': column '{rank_col}' is not available "
            f"(for 'z', re-run the permutation functions with null_sd).")

    if only_above_band:
        d = d[d["above_band"] > 0]

    d = (d.dropna(subset=[rank_col])
           .sort_values(rank_col, ascending=False)
           .reset_index(drop=True))

    if min_separation <= 0:
        return d.head(n)

    picked = []
    for i, row in d.iterrows():
        if all(abs(row["year"] - d.loc[j, "year"]) >= min_separation
               for j in picked):
            picked.append(i)
            if len(picked) == n:
                break
    
    out = d.loc[picked]
    if out_dir:
        path = out_dir / f"{value_col}_top_boundary_years.csv"
        out.to_csv(path, index = False)
        print(f"Saved to {path}")
    return out



def _top_table(top: pd.DataFrame, value_col: str, n: int | None = None) -> pd.DataFrame:
    """Core: the columns shared by the JSD and PRT tables."""
    d = top if n is None else top.head(n)
    return pd.DataFrame({
        "year":            d["year"].astype(int).to_numpy(),
        value_col:         d[value_col].to_numpy(),
        "null_mean":       d["null_mean"].to_numpy(),
        "excess":          d["excess"].to_numpy(),
        "band_units":      d["band_units"].to_numpy(),
        "p_value":         d["p_value"].to_numpy(),
        "n_tokens_before": d["n_tokens_from"].astype(int).to_numpy(),
        "n_tokens_after":  d["n_tokens_to"].astype(int).to_numpy(),
    })


def prt_top_table(prt_top: pd.DataFrame, n: int | None = None, out_dir = None) -> pd.DataFrame:
    """Top PRT years (rows in the order of prt_top)."""
    out = _top_table(prt_top, "prt", n)
    if out_dir:
        path = out_dir / "prt_top_table.csv"
        out.to_csv(path, index = False)
        print(f"Saved to {path}")
    return out


def jsd_top_table(jsd_top: pd.DataFrame, n: int | None = None,
                  cluster_names=None, coverage: float = 0.8, out_dir = None) -> pd.DataFrame:
    """
    Top JSD years, plus a 'clusters' column: a list like
    ['0_name (+12.3 pp, 45%)', ...] with the clusters driving the divergence,
    in order of their contribution, until they cover `coverage` of it.
    pp = change in the cluster's share of tokens from before to after;
    the percentage = the cluster's share of the divergence.
    """
    out = _top_table(jsd_top, "jsd", n)
    names = _normalise_names(cluster_names)

    drivers = []
    for year in out["year"]:
        t = (jsd_distribution_table(jsd_top, int(year))
               .sort_values("contribution", ascending=False))
        t = t[t["contribution"].cumsum().shift(fill_value=0.0) < coverage]
        drivers.append([
            f"{_cluster_display(c, names)} ({chg * 100:+.1f} pp, {share:.0%})"
            for c, chg, share in zip(t["cluster"], t["change"], t["contribution"])])
    out["clusters"] = drivers

    if out_dir:
        path = out_dir / "jsd_top_table.csv"
        out.to_csv(path, index = False)
        print(f"Saved to {path}")

    return out

# --------------------------------------------------------------------------
# 3. JSD distribution table
# --------------------------------------------------------------------------

def _cluster_label_key(label: str):
    """Sort cluster labels numerically when they are integers."""
    try:
        return (0, int(label))
    except ValueError:
        return (1, label)


def jsd_distribution_table(jsd_df: pd.DataFrame, year: int) -> pd.DataFrame:
    """
    Per-cluster table for one boundary year, from the before_<c> / after_<c>
    columns of the JSD results.

    Columns:
        cluster
        before, after    proportion of tokens in the cluster on each side
        change           after - before
        contribution     the cluster's share of the total divergence
                         (sums to 1 over clusters)

    Each cluster's raw contribution to the divergence is
        0.5 * p * log2(p / m) + 0.5 * q * log2(q / m),   m = (p + q) / 2
    which is never negative. The raw contributions sum to the divergence,
    which is the SQUARE of the value in the 'jsd' column when that column
    comes from scipy's jensenshannon (a distance). Expressing them as shares
    of the total avoids the scale issue.
    """
    row = jsd_df.loc[jsd_df["year"] == year]
    if row.empty:
        nearest = jsd_df["year"].iloc[
            (jsd_df["year"] - year).abs().argsort()[:3]].tolist()
        raise ValueError(
            f"Boundary year {year} not in the results "
            f"(skipped for too few tokens, or outside the range). "
            f"Nearest available: {sorted(nearest)}")
    row = row.iloc[0]

    labels = sorted(
        (c[len("before_"):] for c in jsd_df.columns if c.startswith("before_")),
        key=_cluster_label_key)
    if not labels:
        raise ValueError(
            "No before_<cluster> columns found. Re-run the JSD permutation "
            "function with the distribution columns added.")

    p = np.array([row[f"before_{c}"] for c in labels], dtype=float)
    q = np.array([row[f"after_{c}"] for c in labels], dtype=float)
    m = (p + q) / 2

    # rel_entr(p, m) = p * ln(p / m), with 0 where p = 0; divide by ln 2 for
    # base 2, matching the JSD convention used in the analysis.
    raw = 0.5 * (rel_entr(p, m) + rel_entr(q, m)) / np.log(2)
    total = raw.sum()

    return pd.DataFrame({
        "cluster":      labels,
        "before":       p,
        "after":        q,
        "change":       q - p,
        "contribution": raw / total if total > 0 else np.zeros_like(raw),
    })


# --------------------------------------------------------------------------
# 4. Keyword similarity doc permutation
# --------------------------------------------------------------------------

def _unit_table(emb, years, doc_ids, year0, n_years):
    """
    Collapse a word's tokens into (document, year) units.

    If every document has a single date, a unit is just a document. A
    document with tokens in several years becomes several units.

    Returns per-unit embedding sums S (D, dim), token counts n (D,), the
    year index of each unit, and the document code of each unit.
    """
    doc_code = pd.factorize(np.asarray(doc_ids, dtype=object))[0].astype(np.int64)
    codes = doc_code * n_years + (years - year0)
    unit_vals, u = np.unique(codes, return_inverse=True)
    D = len(unit_vals)

    A = sp.csr_matrix((np.ones(len(u)), (u, np.arange(len(u)))),
                      shape=(D, len(u)))
    S = A @ emb                                   # sum of embeddings per unit
    n = np.bincount(u, minlength=D).astype(np.float64)
    return S, n, (unit_vals % n_years).astype(np.int64), unit_vals // n_years


def _window_sums(S, n, unit_year, n_years, lo_idx, hi_idx):
    """Embedding sums and token counts of every window at once, given the
    year assigned to each unit (observed, or shuffled for the null)."""
    D = len(n)
    A = sp.csr_matrix((np.ones(D), (unit_year, np.arange(D))),
                      shape=(n_years, D))
    per_year_sum = A @ S                          # (n_years, dim)
    per_year_n   = A @ n                          # (n_years,)

    # Cumulative sums turn "sum over a window of years" into one subtraction.
    csum = np.vstack([np.zeros((1, S.shape[1])), np.cumsum(per_year_sum, axis=0)])
    cn   = np.concatenate([[0.0], np.cumsum(per_year_n)])
    return csum[hi_idx + 1] - csum[lo_idx], cn[hi_idx + 1] - cn[lo_idx]


def _prototypes(sums, counts):
    """Mean embedding per window; NaN where a window is empty."""
    with np.errstate(invalid="ignore", divide="ignore"):
        p = sums / counts[:, None]
    p[counts == 0] = np.nan
    return p


def _docs_per_window(unit_doc, unit_year, lo_idx, hi_idx):
    """Number of distinct documents contributing to each window."""
    out = np.empty(len(lo_idx), dtype=int)
    for i, (lo, hi) in enumerate(zip(lo_idx, hi_idx)):
        m = (unit_year >= lo) & (unit_year <= hi)
        out[i] = np.unique(unit_doc[m]).size
    return out


def keyword_similarity_permutation_docs(
    embeddings: defaultdict,
    occurrences: defaultdict,
    target_word: str,
    keyword: str,
    window_years: int = 20,
    step_years: int = 1,
    min_tokens: int = 10,
    min_docs: int = 5,
    n_perm: int = 1000,
    ci: float = 95.0,
    seed: int | None = None,
) -> pd.DataFrame:
    """
    Cosine similarity between target_word and keyword prototypes in each
    rolling window, with a permutation baseline that shuffles DOCUMENTS
    across time.

    Windows are half-open and centred on `center`:
        [center - window_years/2, center + window_years/2)
    so every window covers exactly window_years years (window_years must be
    even). A window is kept only if BOTH words have at least min_tokens tokens
    and at least min_docs distinct documents in it.

    Baseline: for each word SEPARATELY, the years are randomly reassigned
    among that word's own documents (a document keeps all its tokens), over
    the whole corpus. The rolling similarity is then recomputed on the same
    windows. Repeating this n_perm times gives, for every window, the null
    mean and a central band. A window can be empty in a permutation; those
    permutations are ignored for that window, and null_frac_empty records the
    share.

    Returns:
        DataFrame with columns: center, similarity, null_mean, null_low,
        null_high, null_frac_empty, n_tokens_target, n_tokens_keyword,
        n_docs_target, n_docs_keyword, and the run parameters.
    """
    if target_word not in embeddings or keyword not in embeddings:
        missing = [w for w in [target_word, keyword] if w not in embeddings]
        raise ValueError(f"Missing embeddings for: {missing}")
    if window_years % 2 != 0:
        raise ValueError(f"window_years must be even (got {window_years}), "
                         f"otherwise the window cannot be centred on a year.")

    rng = np.random.default_rng(seed)

    years_t = np.array([extract_year(o[3]) for o in occurrences[target_word]])
    years_k = np.array([extract_year(o[3]) for o in occurrences[keyword]])

    # float64: similarities sit close to 1, so keep precision in the sums.
    emb_t = np.stack(embeddings[target_word]).astype(np.float64)
    emb_k = np.stack(embeddings[keyword]).astype(np.float64)

    all_years    = np.concatenate([years_t, years_k])
    corpus_start = int(all_years.min())
    corpus_end   = int(all_years.max())
    n_years      = corpus_end - corpus_start + 1
    half         = window_years // 2

    # Window [c - half, c + half) must lie inside [corpus_start, corpus_end]:
    #   c - half >= corpus_start   and   c + half - 1 <= corpus_end
    centers = np.arange(corpus_start + half, corpus_end - half + 2, step_years)
    lo_idx  = centers - half - corpus_start          # first year of the window
    hi_idx  = centers + half - 1 - corpus_start      # LAST year of the window

    # ---- Units: (document, year) per word ------------------------------
    S_t, n_t_u, uy_t, ud_t = _unit_table(
        emb_t, years_t, [o[2] for o in occurrences[target_word]],
        corpus_start, n_years)
    S_k, n_k_u, uy_k, ud_k = _unit_table(
        emb_k, years_k, [o[2] for o in occurrences[keyword]],
        corpus_start, n_years)

    for name, ud in ((target_word, ud_t), (keyword, ud_k)):
        n_multi = len(ud) - len(np.unique(ud))
        if n_multi > 0:
            print(f"NOTE: {n_multi} unit(s) of '{name}' come from documents "
                  f"with tokens in several years; each (document, year) pair "
                  f"is shuffled as a separate unit.")

    # ---- Observed windows and filtering --------------------------------
    sums_t, cnt_t = _window_sums(S_t, n_t_u, uy_t, n_years, lo_idx, hi_idx)
    sums_k, cnt_k = _window_sums(S_k, n_k_u, uy_k, n_years, lo_idx, hi_idx)

    ok = (cnt_t >= min_tokens) & (cnt_k >= min_tokens)
    docs_t = _docs_per_window(ud_t, uy_t, lo_idx, hi_idx)
    docs_k = _docs_per_window(ud_k, uy_k, lo_idx, hi_idx)
    valid = ok & (docs_t >= min_docs) & (docs_k >= min_docs)

    if not valid.any():
        raise ValueError(
            f"No valid windows for '{target_word}' vs '{keyword}'. "
            f"Lower min_tokens/min_docs or increase window_years.")

    centers, lo_idx, hi_idx = centers[valid], lo_idx[valid], hi_idx[valid]
    sim_obs = _cosine_rows(_prototypes(sums_t[valid], cnt_t[valid]),
                           _prototypes(sums_k[valid], cnt_k[valid]))

    # ---- Null: shuffle years among each word's documents ---------------
    sim_null = np.empty((n_perm, len(centers)))
    for i in range(n_perm):
        s_t, c_t = _window_sums(S_t, n_t_u, rng.permutation(uy_t),
                                n_years, lo_idx, hi_idx)
        s_k, c_k = _window_sums(S_k, n_k_u, rng.permutation(uy_k),
                                n_years, lo_idx, hi_idx)
        sim_null[i] = _cosine_rows(_prototypes(s_t, c_t), _prototypes(s_k, c_k))

    lo_ci = (100 - ci) / 2
    hi_ci = 100 - lo_ci

    df = pd.DataFrame({
        "center":           centers,
        "similarity":       sim_obs,
        "null_mean":        np.nanmean(sim_null, axis=0),
        "null_low":         np.nanpercentile(sim_null, lo_ci, axis=0),
        "null_high":        np.nanpercentile(sim_null, hi_ci, axis=0),
        "null_frac_empty":  np.isnan(sim_null).mean(axis=0),
        "n_tokens_target":  cnt_t[valid].astype(int),
        "n_tokens_keyword": cnt_k[valid].astype(int),
        "n_docs_target":    docs_t[valid],
        "n_docs_keyword":   docs_k[valid],
    })

    # Run parameters travel with the results (read by the plot functions).
    df["window_years"] = window_years
    df["step_years"]   = step_years
    df["min_tokens"]   = min_tokens
    df["min_docs"]     = min_docs
    df["ci"]           = ci
    df["n_perm"]       = n_perm
    df["shuffle_unit"] = "document"
    return df

def compute_all_similarities_permutation(
    embeddings: defaultdict,
    occurrences: dict,
    target_word: str,
    keywords: List[str],
    out_dir: Path,
    window_years: int = 20,
    step_years: int = 1,
    min_tokens: int = 10,
    n_perm_sim: int = 1000,
    ci: float = 95.0,
    seed: int | None = None,
    plot: bool = True,
    min_docs: int = 5,
    shuffle_unit: str = "document",
) -> Dict[str, pd.DataFrame]:
    """Rolling similarity of each keyword to target_word with the
    across-time permutation baseline. One CSV (and plot) per pair."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for i, kw in enumerate(k for k in keywords if k != target_word):
        if kw not in embeddings:
            print(f"Skipping '{kw}': not found in embeddings.")
            continue

        print(f"\nComputing similarity: '{target_word}' vs '{kw}'")
        try:
            if shuffle_unit == "document":
                df = keyword_similarity_permutation_docs(
                    embeddings=embeddings, occurrences=occurrences,
                    target_word=target_word, keyword=kw,
                    window_years=window_years, step_years=step_years,
                    min_tokens=min_tokens, min_docs=min_docs,
                    n_perm=n_perm_sim, ci=ci,
                    seed=None if seed is None else seed + i)
            results[kw] = df

            csv_path = (out_dir /
                        f"sim_{target_word}_vs_{kw}"
                        f"_L{window_years}_s{step_years}.csv")
            df.to_csv(csv_path, index=False)
            print(f"  Saved: {csv_path}")

            if plot:
                plot_similarity_with_null(
                    df=df, target_word=target_word, keyword=kw,
                    out_dir=out_dir, window_years=window_years,
                    step_years=step_years, min_tokens=min_tokens, ci=ci,
                )
        except ValueError as e:
            print(f"  Skipping '{kw}': {e}")

    return results

# --------------------------------------------------------------------------
# 5. Summarize and print
# --------------------------------------------------------------------------


def _stored(name, given, *dfs):
    """Explicit value if given, else the first stored value in the tables."""
    if given is not None:
        return given
    for d in dfs:
        if name in d.columns and d[name].notna().any():
            return d[name].dropna().iloc[0]
    return None


def _fmt(x, spec=".3f"):
    return "nan" if x is None or pd.isna(x) else format(x, spec)


def _tested_rows(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """Rows with an observed value that passed the min_tokens/min_docs checks."""
    d = df.dropna(subset=[value_col])
    if "tested" in d.columns:
        d = d[d["tested"].fillna(False).astype(bool)]
    return d


def _cluster_shares(pivot: pd.DataFrame) -> dict:
    """
    Share of all non-outlier tokens per cluster, read from the pivot returned
    by cluster_distribution. Uses its 'relative' row, or computes it from the
    'total' row if that row is missing. Keys are strings.
    """
    cols = [c for c in pivot.columns if c != "total"]
    if "relative" in pivot.index:
        rel = pivot.loc["relative", cols]
    else:
        rel = pivot.loc["total", cols] / pivot.loc["total", "total"]
    return {str(c): float(rel[c]) for c in cols}



def _longest_run(flag, centers, step):
    """Longest run of consecutive True windows (centres at most `step` apart).
    Returns (n_windows, first_centre, last_centre)."""
    best, start, prev, n = (0, None, None), None, None, 0
    for f, c in zip(flag, centers):
        if f and start is not None and c - prev <= step:
            n += 1
        elif f:
            start, n = c, 1
        else:
            start, n = None, 0
        prev = c
        if f and n > best[0]:
            best = (n, start, c)
    return best


def _run_text(run):
    n, a, b = run
    return "none" if n == 0 else f"{a}-{b}, {n} windows"


def similarity_metrics(df: pd.DataFrame, step_years: int | None = None) -> dict:
    """Summary numbers for one target-keyword similarity curve."""
    step = int(_stored("step_years", step_years, df))
    d = (df.dropna(subset=["similarity", "null_low", "null_high"])
           .sort_values("center"))
    c = d["center"].to_numpy()
    s = d["similarity"].to_numpy()
    above = s > d["null_high"].to_numpy()
    below = s < d["null_low"].to_numpy()

    possible = (c[-1] - c[0]) // step + 1       # windows between first and last
    run_a = _longest_run(above, c, step)
    run_b = _longest_run(below, c, step)

    return {
        "n_windows":     len(d),
        "coverage":      len(d) / possible,
        "first_center":  int(c[0]),
        "last_center":   int(c[-1]),
        "mean_sim":      float(s.mean()),
        "mean_null":     float(d["null_mean"].mean()),
        "mean_gap":      float(s.mean() - d["null_mean"].mean()),
        "slope_decade":  float(np.polyfit(c, s, 1)[0] * 10) if len(c) > 1 else np.nan,
        "first_to_last": float(s[-1] - s[0]),
        "min_sim":       float(s.min()),
        "min_year":      int(c[s.argmin()]),
        "max_sim":       float(s.max()),
        "max_year":      int(c[s.argmax()]),
        "pct_above":     float(above.mean()),
        "pct_below":     float(below.mean()),
        "run_above":     _run_text(run_a),
        "run_below":     _run_text(run_b),
    }


def summarize_similarity_results(results: dict, target_word: str) -> pd.DataFrame:
    """
    Print level, trend, range, time outside the null band and the rankings
    across keywords, for the dict returned by
    compute_all_similarities_permutation. Returns the metrics table
    (one row per keyword).
    """
    window = _stored("window_years", None, *results.values())
    step   = _stored("step_years", None, *results.values())
    mt     = _stored("min_tokens", None, *results.values())
    md     = _stored("min_docs", None, *results.values())
    nperm  = _stored("n_perm", None, *results.values())

    table = pd.DataFrame(
        {kw: similarity_metrics(df, step) for kw, df in results.items()}).T

    out = [f"=== Similarity summary: '{target_word}' vs {len(results)} keywords ==="]
    out.append(f"Window: {window} yr | Step: {step} yr | min_tokens={mt}"
               + (f", min_docs={md}" if md is not None else "")
               + (f" | Permutations: {nperm}" if nperm is not None else ""))

    for kw, m in table.iterrows():
        out.append("")
        out.append(f"{kw}: {int(m['n_windows'])} windows ({m['coverage']:.0%} of "
                   f"the range), centres {int(m['first_center'])}-{int(m['last_center'])}")
        out.append(f"  similarity {_fmt(m['mean_sim'])} vs null mean "
                   f"{_fmt(m['mean_null'])} (gap {_fmt(m['mean_gap'], '+.3f')})")
        out.append(f"  trend {_fmt(m['slope_decade'], '+.4f')} per decade; "
                   f"first-to-last window {_fmt(m['first_to_last'], '+.3f')}")
        out.append(f"  range {_fmt(m['min_sim'])} ({int(m['min_year'])}) to "
                   f"{_fmt(m['max_sim'])} ({int(m['max_year'])})")
        out.append(f"  above band {m['pct_above']:.0%} (longest: {m['run_above']}); "
                   f"below band {m['pct_below']:.0%} (longest: {m['run_below']})")

    def ranking(title, col, fmt):
        out.append("")
        out.append(title)
        ranked = table[col].astype(float).sort_values(ascending=False)
        for i, (kw, v) in enumerate(ranked.items(), 1):
            out.append(f"  {i}. {kw} ({_fmt(v, fmt)})")

    ranking("Ranking by mean similarity (highest first)", "mean_sim", ".3f")
    ranking("Ranking by trend per decade (most converging first)",
            "slope_decade", "+.4f")
    print("\n")
    print("\n".join(out))
    return table

def summarize_boundary_results(
    jsd_df: pd.DataFrame,
    prt_df: pd.DataFrame,
    jsd_top: pd.DataFrame,
    prt_top: pd.DataFrame,
    sim_results: dict | None,
    pivot: pd.DataFrame,
    occurrences,
    keyword: str,
    window_years: int | None = None,   # normally read from the tables
    step_years: int | None = None,
    min_tokens: int | None = None,
    min_docs: int | None = None,
    cluster_names=None,                     # list or dict, as in the plots
    coverage: float = 0.8,
    n_sim: int = 3,
) -> dict:
    """
    Print a summary of the JSD and PRT boundary-year results for one keyword:
      - tokens and documents of the keyword, window settings, tested years
      - the clusters with their share of all non-outlier tokens (from pivot)
      - average JSD and PRT over the tested years (with the average null mean)
      - the years in jsd_top and prt_top, in the order given, with value, null
        reference, band units, p-value and counts
      - for each JSD year, the clusters driving the divergence

    The number of years printed is len(jsd_top) / len(prt_top). For each JSD
    year the clusters are listed in order of their contribution until they
    cover `coverage` of the divergence (at least one cluster).

    Returns a dict with the cluster shares and the driving-cluster tables.
    """
    h    = _stored("window_years", window_years, jsd_df, prt_df)
    step = _stored("step_years", step_years, jsd_df, prt_df)
    mt   = _stored("min_tokens", min_tokens, jsd_df, prt_df)
    md   = _stored("min_docs", min_docs, jsd_df, prt_df)
    nperm = _stored("n_perm", None, jsd_df, prt_df)
    p_floor = 1.0 / (int(nperm) + 1) if nperm is not None else None

    names = _normalise_names(cluster_names)
    shares = _cluster_shares(pivot)
    n_clean = int(pivot.loc["total", "total"])      # non-outlier tokens

    occ = occurrences[keyword]
    n_tokens = len(occ)
    n_docs = len({o[2] for o in occ})

    jsd_t = _tested_rows(jsd_df, "jsd")
    prt_t = _tested_rows(prt_df, "prt")

    out = [f"=== Boundary-year summary: '{keyword}' ==="]
    out.append(f"Tokens: {n_tokens:,} ({n_clean:,} non-outlier) | "
               f"Documents: {n_docs:,}")
    out.append(
        f"Half-window: {h} yr (each point compares the {h} yr before t with "
        f"the {h} yr from t) | Step: {step} yr")
    out.append(
        f"Thresholds per side: min_tokens={mt}, min_docs={md}"
        if md is not None else f"Threshold per side: min_tokens={mt}")
    out.append(
        f"Boundary years: JSD {len(jsd_t)} tested of {len(jsd_df)}, "
        f"PRT {len(prt_t)} tested of {len(prt_df)}")

    out.append("")
    out.append("Clusters (share of all non-outlier tokens):")
    for c, s in shares.items():
        out.append(f"  {_cluster_display(c, names)}: {s:.1%}")

    out.append("")
    out.append("Averages over tested years (observed / null mean):")
    out.append(f"  JSD: {_fmt(jsd_t['jsd'].mean())} / {_fmt(jsd_t['null_mean'].mean())}")
    out.append(f"  PRT: {_fmt(prt_t['prt'].mean())} / {_fmt(prt_t['null_mean'].mean())}")

    results = {"cluster_shares": shares, "jsd_clusters": {}}

    def year_lines(top, col, label):
        """Header and one block per row of `top`; yields (row, year)."""
        out.append("")
        out.append(f"Top {len(top)} {label} years (as passed in)")
        for rank, (_, r) in enumerate(top.iterrows(), 1):
            at_floor = (p_floor is not None and pd.notna(r["p_value"])
                        and r["p_value"] <= p_floor * 1.0001)
            p_txt = f"p={_fmt(r['p_value'], '.4f')}" + (" (floor)" if at_floor else "")
            out.append(
                f"  {rank}. t={int(r['year'])}  ({label}={_fmt(r[col])},  "
                f"null mean {_fmt(r['null_mean'])}, excess {_fmt(r['excess'], '+.3f')},  "
                f"band units {_fmt(r['band_units'], '.2f')},  {p_txt})")
            counts = f"     tokens {int(r['n_tokens_from'])}/{int(r['n_tokens_to'])}"
            if "n_docs_from" in r.index and pd.notna(r["n_docs_from"]):
                counts += (f", documents {int(r['n_docs_from'])}/"
                           f"{int(r['n_docs_to'])}")
            out.append(counts + "  (before/after)")
            yield r, int(r["year"])

    # ---- JSD, with the clusters driving each year --------------------------
    for r, year in year_lines(jsd_top, "jsd", "JSD"):
        tbl = (jsd_distribution_table(jsd_df, year)
                 .sort_values("contribution", ascending=False))
        # Keep clusters until `coverage` of the divergence is explained; a
        # cluster is kept if the ones before it cover less than `coverage`.
        tbl = tbl[tbl["contribution"].cumsum().shift(fill_value=0.0) < coverage]
        results["jsd_clusters"][year] = tbl
        out.append(f"     driving clusters (share before -> after, "
                   f"share of divergence; {tbl['contribution'].sum():.0%} covered):")
        for _, c in tbl.iterrows():
            out.append(
                f"       {_cluster_display(c['cluster'], names)}: "
                f"{c['before']:.1%} -> {c['after']:.1%} "
                f"({c['change'] * 100:+.1f} pp), {c['contribution']:.0%} of divergence")

    # ---- PRT ----------------------------------------------------------------
    for _ in year_lines(prt_top, "prt", "PRT"):
        pass

    print("\n".join(out))
    

    # ---- Similarity ----------------------------------------------------------

    if sim_results:
        summarize_similarity_results(results=sim_results, target_word = keyword)

    return results


# --------------------------------------------------------------------------
# 6. Check nearest neighbors
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Small shared helpers
# --------------------------------------------------------------------------

def corpus_mean_vector(embeddings) -> np.ndarray:
    """Mean of all token embeddings of all words (optional centering vector)."""
    total, n = 0.0, 0
    for w in list(embeddings.keys()):
        if len(embeddings[w]):
            X = np.stack(embeddings[w]).astype(np.float64)
            total, n = total + X.sum(axis=0), n + len(X)
    return total / n


def _word_arrays(word, embeddings, occurrences, center=None):
    """Years and (optionally centered) float64 embeddings of one word."""
    years = np.array([extract_year(o[3]) for o in occurrences[word]])
    emb = np.stack(embeddings[word]).astype(np.float64)
    return years, (emb - center if center is not None else emb)


def _window_mean(emb, years, lo, hi):
    """Token count and mean embedding for lo <= year < hi."""
    m = (years >= lo) & (years < hi)
    n = int(m.sum())
    return n, (emb[m].mean(axis=0) if n else None)


def _cos(a, b):
    if a is None or b is None:
        return np.nan
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# --------------------------------------------------------------------------
# Table 1: nearest words in each period, with period-specific vectors
# --------------------------------------------------------------------------

def neighbors_by_period(
    word, t, window_years, embeddings, occurrences,
    min_tokens: int = 10, center=None,
) -> pd.DataFrame:
    """
    For every other word r: similarity of r's prototype BEFORE t to word's
    prototype BEFORE t, and of r's prototype AFTER t to word's prototype
    AFTER t. Both sides move, so this answers "who is near the word in each
    period" (the semantic field), not "who moved".

    Columns: word, n_before, n_after (tokens of r in each window),
    sim_before, sim_after, rank_before, rank_after, delta (= sim_after -
    sim_before). A period's similarity (and rank) is NaN if r has fewer than
    min_tokens tokens in it; delta is NaN if either is missing.
    Returned sorted by the better of the two ranks.
    """
    h = window_years
    years, emb = _word_arrays(word, embeddings, occurrences, center)
    n_b, p_b = _window_mean(emb, years, t - h, t)
    n_a, p_a = _window_mean(emb, years, t, t + h)
    if n_b < min_tokens or n_a < min_tokens:
        raise ValueError(f"'{word}' has {n_b} tokens before and {n_a} after "
                         f"t={t}; need at least {min_tokens} on each side.")

    rows = []
    for r in list(embeddings.keys()):
        if r == word or len(embeddings[r]) == 0:
            continue
        yr, er = _word_arrays(r, embeddings, occurrences, center)
        nb, rb = _window_mean(er, yr, t - h, t)
        na, ra = _window_mean(er, yr, t, t + h)
        rows.append({
            "word": r, "n_before": nb, "n_after": na,
            "sim_before": _cos(rb, p_b) if nb >= min_tokens else np.nan,
            "sim_after":  _cos(ra, p_a) if na >= min_tokens else np.nan,
        })

    df = pd.DataFrame(rows)
    df["rank_before"] = df["sim_before"].rank(ascending=False, method="min")
    df["rank_after"]  = df["sim_after"].rank(ascending=False, method="min")
    df["delta"] = df["sim_after"] - df["sim_before"]
    best = df[["rank_before", "rank_after"]].min(axis=1)
    return df.loc[best.sort_values().index].reset_index(drop=True)


# --------------------------------------------------------------------------
# Table 2: who the word moved toward / away from, with a null
# --------------------------------------------------------------------------

def neighbors_change(
    word, t, window_years, embeddings, occurrences,
    min_tokens: int = 10, n_perm: int = 1000, ci: float = 95.0,
    chunk: int = 200, seed: int | None = None, center=None,
) -> pd.DataFrame:
    """
    For every other word r, with r held FIXED as its global prototype:
        delta = cos(r, p_after) - cos(r, p_before)
    Positive: the word moved toward r. Negative: it moved away. Because r
    does not change, any change comes from `word`.

    Null: the documents of `word` in [t-h, t+h) are reassigned at random to
    'before' or 'after' (a document keeps all its tokens; a document with
    tokens on both sides counts as two units), keeping the number of units
    on each side. delta is recomputed for every r, n_perm times.

    Columns: word, n_tokens (global tokens of r), sim_before, sim_after,
    delta, null_mean, null_sd, z, null_low, null_high, p_value (two-sided).
    Returned sorted by delta, largest first: head() = moved toward,
    tail() = moved away.
    """
    rng = np.random.default_rng(seed)
    h = window_years

    # ---- Fixed reference vectors: global prototype of every other word ----
    vocab, n_tok, R = [], [], []
    for r in list(embeddings.keys()):
        if r == word or len(embeddings[r]) == 0:
            continue
        E = np.stack(embeddings[r]).astype(np.float64)
        if center is not None:
            E = E - center
        g = E.mean(axis=0)
        vocab.append(r); n_tok.append(len(E)); R.append(g / np.linalg.norm(g))
    R = np.stack(R)                                   # (V, dim), unit length

    def cos_to_R(P):                                  # (m, dim) -> (m, V)
        return (P / np.linalg.norm(P, axis=1, keepdims=True)) @ R.T

    # ---- The word's tokens in the two windows, as (document, side) units --
    years, emb = _word_arrays(word, embeddings, occurrences, center)
    doc_ids = np.array([o[2] for o in occurrences[word]], dtype=object)
    idx = np.flatnonzero((years >= t - h) & (years < t + h))
    side = (years[idx] >= t).astype(np.int64)
    n_b, n_a = int((side == 0).sum()), int((side == 1).sum())
    if n_b < min_tokens or n_a < min_tokens:
        raise ValueError(f"'{word}' has {n_b} tokens before and {n_a} after "
                         f"t={t}; need at least {min_tokens} on each side.")

    codes = pd.factorize(doc_ids[idx])[0] * 2 + side
    unit_vals, u = np.unique(codes, return_inverse=True)
    D = len(unit_vals)
    unit_side = unit_vals % 2
    D1 = int((unit_side == 0).sum())
    print(f"'{word}', t={t}: tokens {n_b}/{n_a}, document units {D1}/{D - D1} "
          f"(before/after)")

    A = sp.csr_matrix((np.ones(len(idx)), (u, np.arange(len(idx)))),
                      shape=(D, len(idx)))
    S = A @ emb[idx]                                  # embedding sum per unit
    n = np.bincount(u, minlength=D).astype(np.float64)

    # ---- Observed ---------------------------------------------------------
    bm = unit_side == 0
    p1 = S[bm].sum(axis=0) / n[bm].sum()
    p2 = S[~bm].sum(axis=0) / n[~bm].sum()
    sim_b, sim_a = cos_to_R(p1[None])[0], cos_to_R(p2[None])[0]
    delta = sim_a - sim_b

    # ---- Null: shuffle which units count as 'before' ----------------------
    S_tot, n_tot = S.sum(axis=0), n.sum()
    null = np.empty((n_perm, len(vocab)))
    done = 0
    while done < n_perm:
        b = min(chunk, n_perm - done)
        chosen = np.argsort(rng.random((b, D)), axis=1)[:, :D1]
        member = np.zeros((b, D))
        np.put_along_axis(member, chosen, 1.0, axis=1)
        S1, n1 = member @ S, member @ n
        P1 = S1 / n1[:, None]
        P2 = (S_tot - S1) / (n_tot - n1)[:, None]
        null[done:done + b] = cos_to_R(P2) - cos_to_R(P1)
        done += b

    lo_ci, hi_ci = (100 - ci) / 2, 100 - (100 - ci) / 2
    null_mean = null.mean(axis=0)
    null_sd = null.std(axis=0, ddof=1)
    # Two-sided: how often is a shuffled change at least as far from the
    # null mean as the observed one?
    p = (1 + (np.abs(null - null_mean) >= np.abs(delta - null_mean)).sum(axis=0)) / (n_perm + 1)

    out = pd.DataFrame({
        "word": vocab, "n_tokens": n_tok,
        "sim_before": sim_b, "sim_after": sim_a, "delta": delta,
        "null_mean": null_mean, "null_sd": null_sd,
        "z": (delta - null_mean) / np.where(null_sd > 0, null_sd, np.nan),
        "null_low": np.percentile(null, lo_ci, axis=0),
        "null_high": np.percentile(null, hi_ci, axis=0),
        "p_value": p,
    })
    return out.sort_values("delta", ascending=False).reset_index(drop=True)