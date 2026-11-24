import numpy as np
import os, pickle
import re
import pandas as pd

from collections import defaultdict

from sklearn.decomposition import PCA
from umap import UMAP
from sklearn.cluster import KMeans  # or HDBSCAN for variable cluster sizes
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from hdbscan import HDBSCAN

from scipy.spatial.distance import jensenshannon
from scipy.stats import entropy
from scipy.spatial.distance import pdist
from scipy.spatial.distance import jensenshannon, pdist
from typing import List, Tuple, Optional


import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import logging, warnings, sys
from pathlib import Path

from config import OUT_DIR
from utils import rebucket, make_summary, plot_line
from plotting import _plot_jsd_with_null, plot_cluster_distribution


#OUT_PATH_D3 = "/Users/julia/ma/code/analysis-2-contextualised-embeddings/d3-vis"

# ═══════════════════════════════════════════════════════════════
#  CONFIG — edit this cell only
# ═══════════════════════════════════════════════════════════════

# Each strategy maps a base time_bin (as stored in occurrences) to a
# coarser frame. Edit `bucket_fn` per strategy to match your base granularity.
# Assumes base time_bin is an integer year, or an already-binned decade start.
STRATEGIES = {
    '1y':  lambda year: int(year),
    '5y':  lambda year: int(year - year % 5),
    '10y': lambda year: int(year - year % 10),
    '20y': lambda year: int(year - year % 20),
}

MIN_OCC_PER_FRAME = 5     # minimum occurrences to compute a reliable prototype
TOP_N_NEIGHBORS   = 15    # neighbours exported per keyword per frame

UMAP_N_COMPONENTS    = 20
UMAP_N_NEIGHBORS     = 15
UMAP_MIN_DIST        = 0.0
UMAP_METRIC          = 'cosine'
HDBSCAN_MIN_CLUSTER_SIZE = 10
HDBSCAN_MIN_SAMPLES      = 5
RANDOM_STATE             = 42
KMEANS_N_CLUSTERS       = 10


# OUTPUT_DIR.mkdir(exist_ok=True)
# CACHE_DIR.mkdir(exist_ok=True)

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


log.info("Setup OK")

# def get_df():
#     with open(PARAGRAPHS_PATH, "r", encoding="UTF-8") as f:
#         texts = json.load(f)
#     df = pd.DataFrame(texts)
#     #passages, docs = list(df["text"]), list(df["doc_id"])
#     metadata_df = pd.read_csv(METADATA_PATH)
    
#     df_merged = pd.merge(df, metadata_df, left_on="doc_id", right_index=True)
#     log.info(f"Loading dataframe with {len(df_merged)} rows and {len(df_merged.columns)} columns")
#     return df_merged#

# def load_embeddings(df):

#     with open(EMBEDDINGS_PATH, 'rb') as f:
#         embeddings = pickle.load(f)

#     with open(OCCURRENCES_PATH, 'rb') as f:
#         occurrences = pickle.load(f)
    
    

#     # Build lookup once
#     idx_to_date = df['imprint_date'].to_dict()  # index -> time_bin
#     idx_to_doc = df['doc_id'].to_dict()

#     # Then map over occurrences using doc_idx
#     occurrences_with_bin = {
#         word: [(passage_id, token_id, idx_to_doc.get(passage_id), idx_to_date.get(passage_id)) for passage_id, token_id in occ]
#         for word, occ in occurrences.items()
#     }

#     log.info(f"Loaded occurrences for {len(occurrences_with_bin)} words")

#     # with open(os.path.join(out_path, 'occurrences_with_bin.pkl'), 'rb') as f:
#     #     occurrences_with_bin = pickle.load(f)
    
#     return embeddings, occurrences_with_bin

# def get_time_bin(year_str, strategy):
#     if len(year_str) == 9:
#         year = (int(year_str[:4])+int(year_str[5:]))/2
#     else:
#         year = int(year_str[:4])
    
#     time_period = int(strategy[:strategy.find("y")])
#     if year == 1800:
#         year = 1799
#     return int(year - year % time_period)


# def rebucket(word, occurrences, strategy_name):
#     """
#     Returns:
#         frame_per_occurrence: np.array of frame labels, aligned with
#                                embeddings[word] / cluster_labels[word]
#     """
#     log.info("Calculating time bins")
#     bucket_fn = STRATEGIES[strategy_name]
#     occ = occurrences[word]
#     frames = np.array([get_time_bin(o[3], strategy_name) for o in occ])
#     log.info(frames[:10])
#     return frames

# def load_embeddings_combined():

#     with open(os.path.join(OUT_PATH_EMBEDDINGS, 'combined_embeddings.pkl'), 'rb') as f:
#         embeddings = pickle.load(f)

#     with open(os.path.join(OUT_PATH_EMBEDDINGS, 'combined_occurrences.pkl'), 'rb') as f:
#         occurrences = pickle.load(f)

#     with open(os.path.join(OUT_PATH_EMBEDDINGS, 'combined_occurrences_with_bin.pkl'), 'rb') as f:
#         occurrences_with_bin = pickle.load(f)
    
#     return embeddings, occurrences, occurrences_with_bin

def get_vectors(embeddings, word):
# retrieve all vectors for a word
    vectors = np.array(embeddings[word])  # shape: (n_occurrences, 768)
    #print(f"Retrieving {vectors.shape[0]} occurrences")
    return vectors

def make_2d_vectors(word_vectors):
    pca = PCA(n_components=2)
    vectors_2d = pca.fit_transform(word_vectors)
    return vectors_2d

def visualize_vectors(embeddings_2d, keyword, occurrences, strategy_name, out_dir = None):
    time_bins = rebucket(keyword, occurrences, strategy_name)
    # Map unique time bins to colors
    
    unique_bins = sorted(set(time_bins))
    color_map = dict(zip(unique_bins, plt.cm.viridis(np.linspace(0, 1, len(unique_bins)))))
    colors = [color_map[tb] for tb in time_bins]

    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Plot each bin separately so we get a legend
    for bin_label in unique_bins:
        mask = [i for i, tb in enumerate(time_bins) if tb == bin_label]
        ax.scatter(
            embeddings_2d[mask, 0], embeddings_2d[mask, 1],
            c=[color_map[bin_label]],
            label=bin_label,
            alpha=0.5, s=15
        )

    #Annotate with doc_id
    # for i, (passage_id, token_id, doc_id, time_bin) in enumerate(occurrences[keyword]):
    #     ax.annotate(str(doc_id), (embeddings_2d[i, 0], embeddings_2d[i, 1]),
    #                 xytext=(3, 3), textcoords='offset points',
    #                 fontsize=6, alpha=0.5)

    ax.legend(title='Time bin', bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.set_title(keyword)
    plt.tight_layout()

    if out_dir:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = os.path.join(out_dir, f"pca_vis_{keyword}.svg")
        plt.savefig(output_path, bbox_inches='tight')
    plt.show()
    
def reduce_dimensions(embeddings, keyword, algo='umap', n_components=UMAP_N_COMPONENTS, n_neighbors=UMAP_N_NEIGHBORS, min_dist=UMAP_MIN_DIST, random_state=RANDOM_STATE):
    """For your BERT token embeddings (768 dimensions): reduce to ~50 dimensions first (PCA or UMAP with higher n_components), 
        cluster there, then project to 2D. 768 dimensions has enough noise that an intermediate reduction helps, and clustering 
        algorithms like KMeans and HDBSCAN struggle with the curse of dimensionality at that scale."""
    log.info(f"Calculating {n_components}d vectors")
    vecs = np.array(embeddings[keyword])
    if algo == 'umap':
        reducer = UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=min_dist, random_state=random_state, n_jobs=1)
    elif algo == "pca":
        reducer = PCA(n_components=n_components)
    else:
        print("Choose between UMAP and PCA")
        return False
    
    embeddings_low_d = reducer.fit_transform(vecs)
    print(f"Embeddings of shape {embeddings_low_d.shape}")

    return embeddings_low_d

def cluster_kmeans(embeddings, n_clusters=5, random_state=42):
    # Cluster in 2D space
    clusterer = KMeans(n_clusters=n_clusters, random_state=random_state)
    labels = clusterer.fit_predict(embeddings)
    return labels

def cluster_hdbscan(embeddings, min_cluster_size=10, min_samples=5):
    #print("HDBSCAN")
    clusterer = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples)
    labels = clusterer.fit_predict(embeddings)
    # Note: label -1 means noise/outlier
    return labels

def visualize_clusters(embeddings_2d, labels, keyword, out_dir=None):
    """Visualize clusters; needs 2d vectors"""
   
    fig, ax = plt.subplots(figsize=(10, 8))
    
    unique_labels = sorted(set(labels))
    n_clusters = len([l for l in unique_labels if l >= 0])  # exclude outliers
    cmap = plt.get_cmap('tab20', n_clusters)

    # Plot outliers first (underneath)
    outlier_mask = [l == -1 for l in labels]
    if any(outlier_mask):
        ax.scatter(
            embeddings_2d[outlier_mask, 0], embeddings_2d[outlier_mask, 1],
            c='lightgrey', alpha=0.3, s=10, label='Outliers (-1)'
        )

    # Plot clusters
    cluster_mask = [l >= 0 for l in labels]
    scatter = ax.scatter(
        embeddings_2d[cluster_mask, 0], embeddings_2d[cluster_mask, 1],
        c=[l for l in labels if l >= 0],
        cmap=cmap,
        vmin=-0.5, vmax=n_clusters - 0.5,
        alpha=0.6, s=20
    )

    plt.colorbar(scatter, label='Cluster', ticks=range(n_clusters))
    ax.legend()
    ax.set_title(f'Usage clusters for "{keyword}" (n={len(embeddings_2d)})')
    plt.tight_layout()

    if out_dir:
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            output_path = os.path.join(out_dir, f"clusters_{keyword}.svg")
            plt.savefig(output_path, bbox_inches='tight')
    plt.show()

# def cluster_pipeline(embeddings, algorithm="umap", dim=50):
#     if algorithm not in ["pca","umap"]:
#         print("Choose UMAP or PCA")
#         return False
#     # 1. Dimension reduction
#     embeddings_low_d = reduce_dimensions(embeddings, algorithm, n_components=dim)
#     # 2. Cluster
#     labels = cluster_hdbscan(embeddings_low_d)
    
#     return embeddings_low_d, labels

# def analyze_clusters(labels, embeddings_2d, keyword, occurrences_with_bin, n_top_words=None):
#     """
#     Parameters:
#         labels:        list/array of cluster labels (int, -1 = outlier)
#         embeddings_2d: np.array of shape (n_items, 2)
#         time_bins:     list/array of time bin per item
    
#     Returns:
#         centroids:     dict {cluster_id -> (x, y)}
#         distributions: DataFrame (time_bins x clusters), normalized
#         jsd_matrix:    DataFrame (time_bins x time_bins) of JSD values
#     """
#     time_bins = [occ[3] for occ in occurrences_with_bin[keyword]]
#     df = pd.DataFrame({
#         'label':    labels,
#         'x':        embeddings_2d[:, 0],
#         'y':        embeddings_2d[:, 1],
#         'time_bin': time_bins
#     })


#     # ── a) Centroids per cluster ──────────────────────────────
#     centroids = {}
#     for label, group in df[df['label'] != -1].groupby('label'):
#         centroids[label] = (group['x'].mean(), group['y'].mean())

#     # ── b) Cluster distribution per time bin ─────────────────
#     pivot = df[df['label'] != -1].pivot_table(
#         index='time_bin', columns='label',
#         aggfunc='size', fill_value=0
#     )
#     # Normalize rows to get proportions
#     distributions = pivot.div(pivot.sum(axis=1), axis=0)

#     # ── c) JSD between time bin distributions ────────────────
#     bins = distributions.index.tolist()
#     n = len(bins)
#     jsd_matrix = pd.DataFrame(np.zeros((n, n)), index=bins, columns=bins)

#     for i, bin_i in enumerate(bins):
#         for j, bin_j in enumerate(bins):
#             if i == j:
#                 jsd_matrix.loc[bin_i, bin_j] = 0.0
#             elif i < j:
#                 p = distributions.loc[bin_i].values
#                 q = distributions.loc[bin_j].values
#                 jsd = jensenshannon(p, q, base=2)  # base=2 -> range [0,1]
#                 jsd_matrix.loc[bin_i, bin_j] = jsd
#                 jsd_matrix.loc[bin_j, bin_i] = jsd  # symmetric
    
#     print("Centroids:")
#     for label, (x, y) in centroids.items():
#         print(f"  Cluster {label}: ({x:.3f}, {y:.3f})")

#     print("\nCluster distributions per time bin:")
#     print(distributions.round(3))

#     print("\nJSD matrix:")
#     print(jsd_matrix.round(3))

#     return centroids, pivot, distributions, jsd_matrix



# ═══════════════════════════════════════════════════════════════
#  Cluster distribution across frames + JSD between consecutive frames
# ═══════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════
#  Cluster labels — UMAP + HDBSCAN, computed once per keyword on its
#  FULL embedding set (independent of time-binning strategy), then
#  re-bucketed by whichever strategy is active for distribution analysis.
#  Cached to disk so re-runs and notebook restarts don't recompute.
# ═══════════════════════════════════════════════════════════════



def compute_cluster_labels(embeddings, word, n_components=UMAP_N_COMPONENTS, n_neighbors=UMAP_N_NEIGHBORS, min_dist=UMAP_MIN_DIST, hdbscan=True, kmeans_n_clusters = KMEANS_N_CLUSTERS):
    """
    Runs UMAP -> HDBSCAN on all embeddings for `word`.
    Returns: np.array of labels, aligned with embeddings[word] (-1 = outlier)
    """
    log.info("Computing cluster labels...")
    

    vecs = np.array(embeddings[word])

    if len(vecs) < HDBSCAN_MIN_CLUSTER_SIZE * 2:
        # Too few occurrences to cluster meaningfully — everything is an outlier
        labels = np.full(len(vecs), -1)
    else:
        
        reducer = UMAP(
            n_components=min(n_components, len(vecs) - 2),
            n_neighbors=min(n_neighbors, len(vecs) - 1),
            min_dist=min_dist,
            metric=UMAP_METRIC,
            random_state=RANDOM_STATE
        )
        reduced = reducer.fit_transform(vecs)

        if hdbscan:
            clusterer = HDBSCAN(
                min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE,
                min_samples=HDBSCAN_MIN_SAMPLES,
                metric='euclidean'
            )
            labels = clusterer.fit_predict(reduced)
            log.info("Labels for HDBSCAN")
        else:
            clusterer = KMeans(
                n_clusters=kmeans_n_clusters, 
                random_state=RANDOM_STATE
                )
            labels = clusterer.fit_predict(reduced)
            log.info(f"Labels for K-Means with n={kmeans_n_clusters}")
    
    
    return labels



def cluster_distribution(word, occurrences, labels, strategy_name, plot=True,
                         out_dir: Path = Path(), cluster_names=None):
    """
    Returns:
        pivot:         token counts (frame x cluster) with a 'total' column
                       (tokens per frame), a 'total' row (tokens per cluster;
                       the corner cell is the grand total) and a 'relative'
                       row (total row / grand total, i.e. each cluster's share
                       of all non-outlier tokens; the corner cell is 1)
        distributions: rows normalised to sum to 1 (within-frame shares),
                       computed from the counts WITHOUT the totals
    """
    log.info("Computing cluster distributions...")
    frames = rebucket(word, occurrences, strategy_name)

    df = pd.DataFrame({'frame': frames, 'label': labels})
    df = df[df['label'] != -1]  # drop outliers from distribution

    pivot = df.pivot_table(index='frame', columns='label',
                           aggfunc='size', fill_value=0)

    # Distributions first, from the raw counts, so the totals added below
    # aren't normalised too.
    distributions = pivot.div(pivot.sum(axis=1), axis=0)

    # Totals in place: a 'total' column and a 'total' row.
        # Totals in place: a 'total' column and a 'total' row.
    pivot['total'] = pivot.sum(axis=1)
    pivot.loc['total'] = pivot.sum()

    grand_total = float(pivot.loc['total', 'total'])

    # Cast to float BEFORE adding a row of proportions, then round that row
    # to 3 decimals.
    pivot = pivot.astype(float)
    pivot.loc['relative'] = (pivot.loc['total'] / grand_total).round(3)

    out_dir = Path(out_dir)
    # '%.10g' writes whole numbers without '.0' and keeps the 3 decimals.
    pivot.to_csv(out_dir / f'{word}_{strategy_name}_cluster_counts.csv',
                 index=True, index_label='frame', float_format='%.10g')
    distributions.to_csv(out_dir / f'{word}_{strategy_name}_cluster_distribution.csv',
                         index=True, index_label='frame')

    if plot:
        plot_cluster_distribution(word, distributions, out_dir=out_dir, cluster_names=cluster_names)

    return pivot, distributions

def jsd_consecutive(distributions, keyword, strategy_name):
    """
    JSD between each pair of consecutive frames.
    Returns: DataFrame with columns ['frame_from', 'frame_to', 'jsd']
    """
    frames = sorted(distributions.index.tolist())
    rows = []
    for f1, f2 in zip(frames[:-1], frames[1:]):
        p = distributions.loc[f1].values
        q = distributions.loc[f2].values
        jsd = jensenshannon(p, q, base=2)
        rows.append({'frame_from': f1, 'frame_to': f2, 'jsd': jsd})

    jsd_df = pd.DataFrame(rows)
    
    jsd_df.to_csv(OUT_DIR  / f'{keyword}_{strategy_name}_jsd.csv', index=False)
    return jsd_df

# ---------------------------------------------------------------------------
# Date utility (shared with prt_continuous.py)
# ---------------------------------------------------------------------------

# def extract_year(date_string: str) -> int:
#     match = re.search(r"\d{4}", str(date_string))
#     if not match:
#         raise ValueError(f"No four-digit year found in: '{date_string}'")
#     return int(match.group())


# ---------------------------------------------------------------------------
# Shared: build rolling windows over years
# ---------------------------------------------------------------------------

# def build_year_windows(
#     years: np.ndarray,
#     window_years: int,
#     step_years: int,
# ) -> List[Tuple[int, np.ndarray]]:
#     """
#     Generate window center positions and boolean masks into the token array.

#     Args:
#         years:          Array of years, one per token (already extracted).
#         window_years:   Total width of window in years.
#         step_years:     Step between consecutive window centers.

#     Returns:
#         List of (center_year, boolean_mask) tuples.
#         mask selects tokens falling within this window from the full array.
#     """
#     half = window_years // 2
#     corpus_start = int(years.min())
#     corpus_end   = int(years.max())

#     centers = list(range(
#         corpus_start + half,
#         corpus_end   - half + 1,
#         step_years,
#     ))

#     windows = []
#     for center in centers:
#         mask = (years >= center - half) & (years <= center + half)
#         windows.append((center, mask))

#     return windows


# def jsd_rolling_continuous(
#     occurrences: defaultdict,
#     labels: np.ndarray,
#     keyword: str,
#     out_dir: Path,
#     window_years: int = 20,
#     step_years: int = 5,
#     min_tokens: int = 10,
#     bootstrap: bool = False,
#     n_iter: int = 1000,
#     ci: float = 95.0,
# ) -> pd.DataFrame:
#     """
#     Compute JSD between consecutive rolling window cluster distributions.

#     For each window, cluster label assignments are pooled and a normalised
#     distribution over clusters is computed. Outliers (label == -1) are
#     excluded before computing the distribution.

#     JSD is computed between consecutive window distributions using base-2
#     logarithm, giving values in [0, 1].

#     Bootstrap resamples label assignments within each window to produce
#     confidence intervals on JSD.

#     Args:
#         occurrences:    defaultdict(list) keyword ->
#                         List[(passage_id, token_id, doc_id, date_string)]
#                         Parallel to labels.
#         labels:         np.ndarray of cluster labels, parallel to
#                         occurrences[keyword]. -1 indicates outlier.
#         keyword:        Target word.
#         out_dir:        Output directory.
#         window_years:   Total window width in years.
#         step_years:     Step between window centers in years.
#         min_tokens:     Minimum non-outlier tokens required per window.
#         bootstrap:      If True, compute bootstrap CIs.
#         n_iter:         Bootstrap iterations.
#         ci:             CI width in percent.

#     Returns:
#         DataFrame with columns:
#             center_from, center_to,
#             jsd or (mean_jsd, ci_low, ci_high),
#             n_tokens_from, n_tokens_to
#     """
#     occ_list = occurrences[keyword]

#     if len(occ_list) != len(labels):
#         raise ValueError(
#             f"occurrences and labels not parallel for '{keyword}': "
#             f"{len(occ_list)} vs {len(labels)}"
#         )

#     years      = np.array([extract_year(occ[3]) for occ in occ_list])
#     all_labels = np.array(labels)

#     # All unique non-outlier cluster labels across full corpus
#     # Fixed across all windows so distributions are comparable
#     all_clusters = sorted(set(all_labels[all_labels != -1]))
#     n_clusters   = len(all_clusters)
#     cluster_idx  = {c: i for i, c in enumerate(all_clusters)}

#     if n_clusters < 2:
#         raise ValueError(
#             f"Need at least 2 clusters for JSD, found {n_clusters}."
#         )

#     print(f"\nJSD | Keyword: '{keyword}'")
#     print(f"Corpus year range: {years.min()}–{years.max()}")
#     print(f"Clusters: {all_clusters}")
#     print(f"Window: {window_years}yr | Step: {step_years}yr")

#     raw_windows = build_year_windows(years, window_years, step_years)

#     def compute_distribution(label_subset: np.ndarray) -> np.ndarray:
#         """Normalised cluster distribution, outliers excluded."""
#         valid = label_subset[label_subset != -1]
#         if len(valid) == 0:
#             return None
#         counts = np.zeros(n_clusters)
#         for lbl in valid:
#             counts[cluster_idx[lbl]] += 1
#         return counts / counts.sum()

#     # Build valid windows
#     windows = []
#     for center, mask in raw_windows:
#         window_labels = all_labels[mask]
#         valid_labels  = window_labels[window_labels != -1]
#         if len(valid_labels) < min_tokens:
#             print(f"  Skipping center={center} "
#                   f"({len(valid_labels)} valid tokens < {min_tokens})")
#             continue
#         windows.append((center, window_labels))

#     print(f"Valid windows: {len(windows)}")

#     if len(windows) < 2:
#         raise ValueError(
#             f"Need at least 2 valid windows. "
#             f"Lower min_tokens or increase window_years."
#         )

#     lo_ci = (100 - ci) / 2
#     hi_ci = 100 - lo_ci

#     if bootstrap:
#         n = min(
#             len(w_labels[w_labels != -1])
#             for _, w_labels in windows
#         )
#         print(f"Bootstrap subsample size n={n}")

#     rows = []
#     for (c1, labels1), (c2, labels2) in zip(windows[:-1], windows[1:]):
#         valid1 = labels1[labels1 != -1]
#         valid2 = labels2[labels2 != -1]

#         if not bootstrap:
#             p = compute_distribution(labels1)
#             q = compute_distribution(labels2)
#             jsd = float(jensenshannon(p, q, base=2))
#             rows.append({
#                 "center_from":   c1,
#                 "center_to":     c2,
#                 "jsd":           jsd,
#                 "n_tokens_from": len(valid1),
#                 "n_tokens_to":   len(valid2),
#             })

#         else:
#             jsd_values = np.empty(n_iter)
#             for i in range(n_iter):
#                 s1 = valid1[np.random.choice(len(valid1), size=n, replace=True)]
#                 s2 = valid2[np.random.choice(len(valid2), size=n, replace=True)]
#                 p  = np.zeros(n_clusters)
#                 q  = np.zeros(n_clusters)
#                 for lbl in s1:
#                     p[cluster_idx[lbl]] += 1
#                 for lbl in s2:
#                     q[cluster_idx[lbl]] += 1
#                 p /= p.sum()
#                 q /= q.sum()
#                 jsd_values[i] = float(jensenshannon(p, q, base=2))

#             rows.append({
#                 "center_from":   c1,
#                 "center_to":     c2,
#                 "mean_jsd":      float(np.mean(jsd_values)),
#                 "ci_low":        float(np.percentile(jsd_values, lo_ci)),
#                 "ci_high":       float(np.percentile(jsd_values, hi_ci)),
#                 "n_tokens_from": len(valid1),
#                 "n_tokens_to":   len(valid2),
#                 "n_samples":     n,
#             })

#     jsd_df = pd.DataFrame(rows)

#     out_dir = Path(out_dir)
#     out_dir.mkdir(parents=True, exist_ok=True)
#     suffix   = "bootstrap" if bootstrap else "simple"
#     csv_path = (out_dir /
#                 f"{keyword}_jsd_continuous"
#                 f"_w{window_years}_s{step_years}_{suffix}.csv")
#     jsd_df.to_csv(csv_path, index=False)
#     print(f"Saved CSV: {csv_path}")

#     _plot_continuous(
#         df=jsd_df,
#         value_col="mean_jsd" if bootstrap else "jsd",
#         ylabel="JSD (base 2)",
#         keyword=keyword,
#         metric="jsd",
#         out_dir=out_dir,
#         window_years=window_years,
#         step_years=step_years,
#         bootstrap=bootstrap,
#     )

#     return jsd_df

# def _plot_continuous(
#     df: pd.DataFrame,
#     value_col: str,
#     ylabel: str,
#     keyword: str,
#     metric: str,
#     out_dir: Path,
#     window_years: int,
#     step_years: int,
#     bootstrap: bool,
#     figsize: Tuple[int, int] = (12, 4),
#     color: str = "#2c7bb6",
# ) -> None:
#     """
#     Plot a between-window metric (JSD) as a curve over time.
#     X axis is midpoint between consecutive window centers.
#     """
#     x = (df["center_from"] + df["center_to"]) / 2

#     fig, ax = plt.subplots(figsize=figsize)

#     if bootstrap:
#         ax.fill_between(x, df["ci_low"], df["ci_high"],
#                         alpha=0.2, color=color,
#                         label=f"95% CI (n={df['n_samples'].iloc[0]})")
#         ax.plot(x, df[value_col], "o-", color=color,
#                 linewidth=1.5, markersize=4, label=f"Mean {metric.upper()}")
#     else:
#         ax.plot(x, df[value_col], "o-", color=color,
#                 linewidth=1.5, markersize=4, label=metric.upper())

#     ax.set_xlabel("Year (midpoint between window centers)", fontsize=10)
#     ax.set_ylabel(ylabel, fontsize=10)
#     ax.set_title(
#         f"Rolling {metric.upper()} — '{keyword}'"
#         f"(window={window_years}yr, step={step_years}yr)",
#         fontsize=10, pad=12,
#     )
#     ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
#     ax.grid(axis="y", linestyle="--", alpha=0.4)
#     ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)
#     ax.legend(fontsize=8)
#     plt.tight_layout()

#     suffix = "bootstrap" if bootstrap else "simple"
#     for ext in ("png", "svg"):
#         path = (out_dir /
#                 f"{keyword}_{metric}_continuous"
#                 f"_w{window_years}_s{step_years}_{suffix}.{ext}")
#         fig.savefig(path, dpi=150, bbox_inches="tight")
#         print(f"Saved plot: {path}")
#     plt.show()


    
# # ═══════════════════════════════════════════════════════════════
# # JSD (as of 26/10/2026)
# # ═══════════════════════════════════════════════════════════════
# def _jsd_from_indices(idx1: np.ndarray, idx2: np.ndarray, n_clusters: int) -> float:
#     """
#     JSD (base 2) between the cluster distributions of two sets of tokens.

#     Args:
#         idx1, idx2:  integer arrays of cluster indices (0..n_clusters-1),
#                      one entry per token, outliers already removed.
#         n_clusters:  total number of clusters. Passing it to bincount keeps the
#                      distribution vectors the same length for every window,
#                      even if a cluster is absent from a window.
#     """
#     # np.bincount counts how many tokens fall in each cluster (replaces the
#     # slow Python for-loop); dividing by the token count normalises to a
#     # probability distribution.
#     p = np.bincount(idx1, minlength=n_clusters) / len(idx1)
#     q = np.bincount(idx2, minlength=n_clusters) / len(idx2)

#     # NOTE: scipy's jensenshannon returns the Jensen-Shannon *distance*, i.e.
#     # the square root of the divergence. Kept as-is so results stay comparable
#     # with your earlier runs. Square it if you want the divergence itself.
#     return float(jensenshannon(p, q, base=2))

# # def _plot_jsd_with_null(
# #     df: pd.DataFrame,
# #     keyword: str,
# #     out_dir: Path,
# #     window_years: int,
# #     step_years: int,
# #     ci: float,
# #     figsize: Tuple[int, int] = (12, 4),
# #     color: str = "#2c7bb6",
# #     null_color: str = "#888888",
# # ) -> None:
# #     """
# #     Plot observed JSD as a curve over time, with the permutation null band
# #     underneath. Styled to match _plot_continuous.

# #     X axis is the boundary year if the dataframe has a 'year' column
# #     (boundary version), otherwise the midpoint between the two window
# #     centres (consecutive-window version).
# #     """
# #     out_dir = Path(out_dir)

# #     if "year" in df.columns:
# #         x = df["year"]
# #         xlabel = "Boundary year t"
# #     else:
# #         x = (df["center_from"] + df["center_to"]) / 2
# #         xlabel = "Year (midpoint between window centers)"

# #     fig, ax = plt.subplots(figsize=figsize)

# #     # Null band: where JSD is expected to fall if there is NO real change.
# #     # Same alpha as the bootstrap CI band in _plot_continuous.
# #     ax.fill_between(x, df["null_low"], df["null_high"],
# #                     alpha=0.2, color=color,
# #                     label=f"Null band ({ci:.0f}%)")

# #     # Null mean: the noise baseline (finite-sample bias of JSD).
# #     ax.plot(x, df["null_mean"], "--", color=null_color,
# #             linewidth=1.0, label="Null mean")

# #     # Observed JSD: identical line/marker style to _plot_continuous.
# #     ax.plot(x, df["jsd"], "o-", color=color,
# #             linewidth=1.5, markersize=4, label="JSD")

# #     ax.set_xlabel(xlabel, fontsize=10)
# #     ax.set_ylabel("JSD (base 2)", fontsize=10)
# #     ax.set_title(
# #         f"JSD vs. permutation null — '{keyword}' "
# #         f"(window={window_years}yr, step={step_years}yr)",
# #         fontsize=10, pad=12,
# #     )
# #     ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
# #     ax.grid(axis="y", linestyle="--", alpha=0.4)
# #     ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)
# #     ax.legend(fontsize=8)
# #     plt.tight_layout()

# #     for ext in ("png", "svg"):
# #         path = (out_dir /
# #                 f"{keyword}_jsd_permutation"
# #                 f"_w{window_years}_s{step_years}.{ext}")
# #         fig.savefig(path, dpi=150, bbox_inches="tight")
# #         print(f"Saved plot: {path}")
# #     plt.show()

# def jsd_boundary_permutation(
#     occurrences: defaultdict,
#     labels: np.ndarray,
#     keyword: str,
#     out_dir: Path,
#     half_window_years: int = 10,
#     step_years: int = 1,
#     min_tokens: int = 10,
#     n_perm: int = 1000,
#     ci: float = 95.0,
#     seed: int | None = None,
#     plot: bool = True,
# ) -> pd.DataFrame:
#     """
#     For each boundary year t, compare the cluster distribution of tokens in
#     [t - half_window_years, t) with that in [t, t + half_window_years), and
#     test the observed JSD against a permutation null.

#     The two windows are adjacent but never overlap, so the permutation test
#     is valid for every point. Moving t forward by step_years=1 gives one
#     data point per year.
#     """
#     occ_list = occurrences[keyword]
#     if len(occ_list) != len(labels):
#         raise ValueError("occurrences and labels not parallel.")

#     rng = np.random.default_rng(seed)
#     w = half_window_years

#     years      = np.array([extract_year(occ[3]) for occ in occ_list])
#     all_labels = np.array(labels)

#     # Fixed cluster set, defined once from the full corpus (as before).
#     all_clusters = sorted(set(all_labels[all_labels != -1]))
#     n_clusters   = len(all_clusters)
#     cluster_idx  = {c: i for i, c in enumerate(all_clusters)}
#     if n_clusters < 2:
#         raise ValueError(f"Need at least 2 clusters, found {n_clusters}.")

#     # Drop outliers up front, and convert labels to integer indices once,
#     # so every window is just a boolean mask on these two parallel arrays.
#     keep      = all_labels != -1
#     years     = years[keep]
#     cluster_i = np.array([cluster_idx[l] for l in all_labels[keep]], dtype=int)

#     lo_ci = (100 - ci) / 2
#     hi_ci = 100 - lo_ci

#     rows = []
#     # t runs over every year where both full windows fit inside the data.
#     for t in range(years.min() + w, years.max() - w + 2, step_years):

#         # Half-open intervals: year t belongs only to the "after" window,
#         # so no token can ever be in both groups.
#         idx_before = cluster_i[(years >= t - w) & (years < t)]
#         idx_after  = cluster_i[(years >= t)     & (years < t + w)]
#         n1, n2 = len(idx_before), len(idx_after)

#         # Skip boundaries where either side is too sparse to be meaningful.
#         if n1 < min_tokens or n2 < min_tokens:
#             continue

#         # Observed JSD across the boundary.
#         observed = _jsd_from_indices(idx_before, idx_after, n_clusters)

#         # Full cluster distributions of both windows (proportions over the
#         # non-outlier tokens, as used for the JSD).
#         p_before = np.bincount(idx_before, minlength=n_clusters) / n1
#         p_after  = np.bincount(idx_after,  minlength=n_clusters) / n2

#         # Null: pool THIS pair only, shuffle, split back into sizes n1/n2.
#         pooled   = np.concatenate([idx_before, idx_after])
#         null_jsd = np.empty(n_perm)
#         for i in range(n_perm):
#             shuffled    = rng.permutation(pooled)
#             null_jsd[i] = _jsd_from_indices(shuffled[:n1], shuffled[n1:], n_clusters)

#         null_mean = float(np.mean(null_jsd))
#         rows.append({
#             "year":          t,   # the boundary year, used as the x-axis
#             "jsd":           observed,
#             "null_mean":     null_mean,
#             "null_low":      float(np.percentile(null_jsd, lo_ci)),
#             "null_high":     float(np.percentile(null_jsd, hi_ci)),
#             "jsd_excess":    observed - null_mean,
#             "p_value":       float((1 + np.sum(null_jsd >= observed)) / (n_perm + 1)),
#             "n_tokens_from": n1,
#             "n_tokens_to":   n2,
#             **{f"before_{c}": float(p_before[i]) for c, i in cluster_idx.items()},
#             **{f"after_{c}":  float(p_after[i])  for c, i in cluster_idx.items()},
#         })

#     jsd_df = pd.DataFrame(rows)
#     # Mean observed JSD over all valid boundary years (constant column).
#     jsd_df["mean_jsd"] = jsd_df["jsd"].mean()
#     # ------------------------------------------------------------------
#     # Save results
#     # ------------------------------------------------------------------
#     out_dir = Path(out_dir)
#     out_dir.mkdir(parents=True, exist_ok=True)
#     csv_path = (out_dir /
#                 f"{keyword}_jsd_continuous"
#                 f"_w{half_window_years}_s{step_years}_permutation.csv")
#     jsd_df.to_csv(csv_path, index=False)
#     print(f"Saved CSV: {csv_path}")
#     if plot:
#         _plot_jsd_with_null(
#             df=jsd_df,
#             keyword=keyword,
#             out_dir=out_dir,
#             window_years=half_window_years,
#             step_years=step_years,
#             ci=ci,
#         )

#     return jsd_df

# #
# # Get top
# #

# def top_boundary_years(
#     df: pd.DataFrame,
#     value_col: str,
#     n: int = 3,
#     min_separation: int = 0,
# ) -> pd.DataFrame:
#     """
#     Rows with the n highest values of value_col.

#     min_separation: minimum distance in years between returned rows. With 0
#     you get the literal top n. With e.g. 10, picks are greedy: take the
#     highest, skip every boundary year closer than min_separation to a row
#     already taken, take the next highest, and so on.
#     """
#     d = (df.dropna(subset=[value_col])
#            .sort_values(value_col, ascending=False)
#            .reset_index(drop=True))

#     if min_separation <= 0:
#         return d.head(n)

#     picked = []
#     for i, row in d.iterrows():
#         if all(abs(row["year"] - d.loc[j, "year"]) >= min_separation
#                for j in picked):
#             picked.append(i)
#             if len(picked) == n:
#                 break
#     return d.loc[picked]


# def top_jsd_prt(
#     jsd_df: pd.DataFrame,
#     prt_df: pd.DataFrame,
#     n: int = 3,
#     by: str = "value",          # "value" | "excess"
#     min_separation: int = 0,
# ) -> dict:
#     """
#     Top n boundary years for JSD and for PRT.

#     by="value":  highest observed JSD / PRT.
#     by="excess": highest observed minus null mean (jsd_excess / prt_excess),
#                  which removes the finite-sample baseline.

#     Returns {"jsd": DataFrame, "prt": DataFrame}.
#     """
#     if by not in ("value", "excess"):
#         raise ValueError("by must be 'value' or 'excess'.")
#     jsd_col = "jsd" if by == "value" else "jsd_excess"
#     prt_col = "prt" if by == "value" else "prt_excess"
#     return {
#         "jsd": top_boundary_years(jsd_df, jsd_col, n, min_separation),
#         "prt": top_boundary_years(prt_df, prt_col, n, min_separation),
#     }

# ═══════════════════════════════════════════════════════════════
#  2. Average pairwise distance within each time bin
# ═══════════════════════════════════════════════════════════════

def compute_avg_pairwise_distance(embeddings, occurrences, word, strategy_name, metric='cosine'):
    """
    Average pairwise distance among all token embeddings of `word`
    within each time bin.

    Returns:
        dict { time_bin -> avg_pairwise_distance }
    """
    vecs   = np.array(embeddings[word])
    frames = rebucket(word, occurrences, strategy_name)

    rows = []
    result = {}
    for frame in sorted(set(frames)):
        mask = frames == frame
        frame_vecs = vecs[mask]

        if len(frame_vecs) < 2:
            continue  # need at least 2 points for a pairwise distance

        distances = pdist(frame_vecs, metric=metric)
        apd = distances.mean()
        result[frame] = apd
        rows.append({'frame': frame, 'apd': apd})
    apd_df = pd.DataFrame(rows)
    
    apd_df.to_csv(OUT_DIR  / f'{word}_{strategy_name}_apd.csv', index=False)
    

    return apd_df


def plot_avg_pairwise_distance(apd_df, word, strategy_name, metric='cosine'):
    """
    Plot average pairwise distance among token embeddings of `word`
    across time bins, as a line plot.
    """

    frames = list(apd_df["frame"])
    values = list(apd_df["apd"])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(frames, values, marker='o', color='#6e8dc8')
    ax.set_xlabel('Time bin')
    ax.set_ylabel(f'Avg pairwise {metric} distance')
    ax.set_title(f'Within-bin token dispersion — "{word}" ({strategy_name})')
    ax.grid(alpha=0.3)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    out_path = OUT_DIR / f"avg_pairwise_distance_{word}_{strategy_name}.svg"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.show()

    # ---------------------------------------------------------------------------
# APD rolling window
# ---------------------------------------------------------------------------

# def apd_rolling_continuous(
#     embeddings: defaultdict,
#     occurrences: defaultdict,
#     keyword: str,
#     out_dir: Path,
#     window_years: int = 20,
#     step_years: int = 5,
#     min_tokens: int = 10,
#     metric: str = "cosine",
#     bootstrap: bool = False,
#     n_iter: int = 1000,
#     ci: float = 95.0,
# ) -> pd.DataFrame:
#     """
#     Compute average pairwise distance (APD) within each rolling window.

#     APD is an intra-window measure of semantic dispersion — how spread
#     out the token embeddings of a word are within a given period.
#     A higher APD indicates more diverse usages; a lower APD indicates
#     more uniform usage.

#     Unlike PRT and JSD which measure change between consecutive windows,
#     APD is reported per window center, giving a curve of dispersion
#     over time rather than a curve of change.

#     Bootstrap resamples embeddings within each window.

#     Args:
#         embeddings:     defaultdict(list) keyword -> List[np.ndarray]
#         occurrences:    defaultdict(list) keyword ->
#                         List[(passage_id, token_id, doc_id, date_string)]
#                         Parallel to embeddings[keyword].
#         keyword:        Target word.
#         out_dir:        Output directory.
#         window_years:   Total window width in years.
#         step_years:     Step between window centers in years.
#         min_tokens:     Minimum tokens required per window.
#         metric:         Distance metric for pdist. Default "cosine".
#         bootstrap:      If True, compute bootstrap CIs.
#         n_iter:         Bootstrap iterations.
#         ci:             CI width in percent.

#     Returns:
#         DataFrame with columns:
#             center,
#             apd or (mean_apd, ci_low, ci_high),
#             n_tokens
#     """
#     emb_list = embeddings[keyword]
#     occ_list = occurrences[keyword]

#     if len(emb_list) != len(occ_list):
#         raise ValueError(
#             f"embeddings and occurrences not parallel for '{keyword}': "
#             f"{len(emb_list)} vs {len(occ_list)}"
#         )

#     years     = np.array([extract_year(occ[3]) for occ in occ_list])
#     emb_array = np.stack(emb_list)  # (n_tokens, embed_dim)

#     print(f"\nAPD | Keyword: '{keyword}'")
#     print(f"Corpus year range: {years.min()}–{years.max()}")
#     print(f"Window: {window_years}yr | Step: {step_years}yr | Metric: {metric}")

#     raw_windows = build_year_windows(years, window_years, step_years)

#     lo_ci = (100 - ci) / 2
#     hi_ci = 100 - lo_ci

#     # Build valid windows
#     windows = []
#     for center, mask in raw_windows:
#         pooled = emb_array[mask]
#         if len(pooled) < min_tokens:
#             print(f"  Skipping center={center} "
#                   f"({len(pooled)} tokens < {min_tokens})")
#             continue
#         windows.append((center, pooled))

#     print(f"Valid windows: {len(windows)}")

#     if bootstrap:
#         n = min(len(pooled) for _, pooled in windows)
#         print(f"Bootstrap subsample size n={n}")

#     rows = []
#     for center, pooled in windows:

#         if not bootstrap:
#             apd = float(pdist(pooled, metric=metric).mean())
#             rows.append({
#                 "center":   center,
#                 "apd":      apd,
#                 "n_tokens": len(pooled),
#             })

#         else:
#             apd_values = np.empty(n_iter)
#             for i in range(n_iter):
#                 idx     = np.random.choice(len(pooled), size=n, replace=True)
#                 sample  = pooled[idx]
#                 apd_values[i] = float(pdist(sample, metric=metric).mean())

#             rows.append({
#                 "center":   center,
#                 "mean_apd": float(np.mean(apd_values)),
#                 "ci_low":   float(np.percentile(apd_values, lo_ci)),
#                 "ci_high":  float(np.percentile(apd_values, hi_ci)),
#                 "n_tokens": len(pooled),
#                 "n_samples": n,
#             })

#     apd_df = pd.DataFrame(rows)

#     out_dir = Path(out_dir)
#     out_dir.mkdir(parents=True, exist_ok=True)
#     suffix   = "bootstrap" if bootstrap else "simple"
#     csv_path = (out_dir /
#                 f"{keyword}_apd_continuous"
#                 f"_w{window_years}_s{step_years}_{suffix}.csv")
#     apd_df.to_csv(csv_path, index=False)
#     print(f"Saved CSV: {csv_path}")

#     # APD uses center directly on x axis (not midpoint between two windows)
#     _plot_continuous_apd(
#         df=apd_df,
#         value_col="mean_apd" if bootstrap else "apd",
#         keyword=keyword,
#         out_dir=out_dir,
#         window_years=window_years,
#         step_years=step_years,
#         bootstrap=bootstrap,
#     )

#     return apd_df


# # ---------------------------------------------------------------------------
# # Shared plot utilities
# # ---------------------------------------------------------------------------


# def _plot_continuous_apd(
#     df: pd.DataFrame,
#     value_col: str,
#     keyword: str,
#     out_dir: Path,
#     window_years: int,
#     step_years: int,
#     bootstrap: bool,
#     figsize: Tuple[int, int] = (12, 4),
#     color: str = "#d7542d",
# ) -> None:
#     """
#     Plot APD per window center as a curve over time.
#     X axis is the window center year directly.
#     """
#     x = df["center"]

#     fig, ax = plt.subplots(figsize=figsize)

#     if bootstrap:
#         ax.fill_between(x, df["ci_low"], df["ci_high"],
#                         alpha=0.2, color=color,
#                         label=f"95% CI (n={df['n_samples'].iloc[0]})")
#         ax.plot(x, df[value_col], "o-", color=color,
#                 linewidth=1.5, markersize=4, label="Mean APD")
#     else:
#         ax.plot(x, df[value_col], "o-", color=color,
#                 linewidth=1.5, markersize=4, label="APD")

#     ax.set_xlabel("Window center year", fontsize=10)
#     ax.set_ylabel("Average pairwise distance", fontsize=10)
#     ax.set_title(
#         f"Rolling APD — '{keyword}"
#         f"(window={window_years}yr, step={step_years}yr)",
#         fontsize=10, pad=12,
#     )
#     ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
#     ax.grid(axis="y", linestyle="--", alpha=0.4)
#     ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)
#     ax.legend(fontsize=8)
#     plt.tight_layout()

#     suffix = "bootstrap" if bootstrap else "simple"
#     for ext in ("png", "svg"):
#         path = (out_dir /
#                 f"{keyword}_apd_continuous"
#                 f"_w{window_years}_s{step_years}_{suffix}.{ext}")
#         fig.savefig(path, dpi=150, bbox_inches="tight")
#         print(f"Saved plot: {path}")
#     plt.show()

#     ############################


# def cluster_tfidf_labels(word, occurrences, df, labels, top_n=10, ngram_range=(1, 2)):
#     """
#     For each cluster of a word's token occurrences, extract the most salient
#     terms/bigrams using TF-IDF, treating each cluster as a pseudo-document.

#     Parameters:
#         word:        target word
#         occurrences: dict { word -> list of (passage_id, doc_id, token_id, imprint_date) }
#         df:          DataFrame with columns 'doc_id' and 'text'
#         labels:      array-like of cluster labels aligned with occurrences[word]
#         top_n:       number of top terms to return per cluster
#         ngram_range: tuple (min_n, max_n), default (1,2) gives unigrams + bigrams

#     Returns:
#         dict { cluster_id -> [(term, tfidf_score), ...] }
#     """
#     occ      = occurrences[word]
#     labels   = np.array(labels)
#     doc_text = df.set_index('doc_id')['text'].to_dict()

#     # Build one pseudo-document per cluster by concatenating all passage texts
#     cluster_ids = sorted(set(labels))
#     cluster_docs = {}
#     for cluster_id in cluster_ids:
#         if cluster_id == -1:
#             continue  # skip outliers
#         mask     = labels == cluster_id
#         doc_ids  = [occ[i][1] for i, m in enumerate(mask) if m]
#         texts    = [str(doc_text.get(doc_id, '')) for doc_id in doc_ids]
#         cluster_docs[cluster_id] = ' '.join(texts)

#     if not cluster_docs:
#         print(f"No valid clusters for '{word}'")
#         return {}

#     cluster_ids_ordered = list(cluster_docs.keys())
#     corpus = [cluster_docs[c] for c in cluster_ids_ordered]

#     # Fit TF-IDF across all cluster pseudo-documents
#     vectorizer = TfidfVectorizer(
#         ngram_range=ngram_range,
#         stop_words='english',
#         min_df=1,
#         sublinear_tf=True   # log normalization — dampens effect of very frequent terms
#     )
#     tfidf_matrix = vectorizer.fit_transform(corpus)
#     feature_names = vectorizer.get_feature_names_out()

#     # Extract top_n terms per cluster
#     result = {}
#     for i, cluster_id in enumerate(cluster_ids_ordered):
#         row     = tfidf_matrix[i].toarray().flatten()
#         top_idx = np.argsort(row)[::-1][:top_n]
#         result[cluster_id] = [(feature_names[j], float(row[j])) for j in top_idx if row[j] > 0]
    
#     for cluster_id, terms in result.items():
#         print(f"\nCluster {cluster_id}:")
#         for term, score in terms:
#             print(f"  {term:30s} {score:.4f}")

#     return result
    
def get_paradigmatic_texts(embeddings, occurrences, df, keyword, labels, top_n=5):
    
    occ     = occurrences[keyword]
    vecs    = np.array(embeddings[keyword])
    labels  = np.array(labels)
    doc_text = df.set_index('p_id')['text'].to_dict()

    results = {}
    cluster_ids = sorted(set(labels))
    
    for cluster_id in cluster_ids:
        if cluster_id == -1:
            continue

        mask                = labels == cluster_id
        cluster_vecs        = vecs[mask]
        cluster_occ         = [occ[i] for i, m in enumerate(mask) if m]

        # Centroid
        centroid = cluster_vecs.mean(axis=0)

        # Cosine similarity of each embedding to centroid
        sims = cosine_similarity(cluster_vecs, centroid.reshape(1, -1)).flatten()

        # Get top_n closest to centroid
        top_indices = np.argsort(sims)[::-1][:top_n]

        paradigmatic = []
        for idx in top_indices:
            passage_id  = cluster_occ[idx][0]
            token_id  = cluster_occ[idx][1]
            text    = doc_text.get(passage_id, '')
            paradigmatic.append({
                'cluster_id': cluster_id,
                'passage_id': passage_id,
                'token_id':   token_id,
                'text':       text,
                'similarity': float(sims[idx])
            })

        results[cluster_id] = paradigmatic
    
    print_paradigmatic_texts(results, keyword, window=20)
    texts_df = print_paradigmatic_texts_df(results)
    
    return results, texts_df

def get_concordance(text, keyword, window=5):
    """
    Find all occurrences of keyword in text (including as substring)
    and return surrounding context of `window` words on each side.
    """
    results = []
    pattern = re.compile(re.escape(keyword), re.IGNORECASE)

    for match in pattern.finditer(text):
        start = match.start()
        end   = match.end()

        left_text  = text[:start].rstrip()
        left_words = left_text.split()[-window:]
        left       = ' '.join(left_words)

        right_text  = text[end:].lstrip()
        right_words = right_text.split()[:window]
        right       = ' '.join(right_words)

        context = f"{left} [{match.group()}] {right}"
        results.append(context)

    return results

def print_paradigmatic_texts(texts: dict, keyword: str, window=50):
    for cluster_id, items in texts.items():
        print(cluster_id)
        for item in items:
            contexts = get_concordance(item["text"], keyword, window=window)
            for c in contexts:
                print(c)

def print_paradigmatic_texts_df(texts):
    rows = []
    for cluster_id, paradigmatic in texts.items():
            for item in paradigmatic:
                rows.append({
                    'cluster_id': cluster_id,
                    **item  # unpacks passage_id, text, similarity
                })

    df = pd.DataFrame(rows)
    return df
    

# def token_analysis(df_paragraphs, embeddings, occurrences, keyword: str, strategy_name: str):
    
    
#     log.info(f"Keyword {keyword} strategy {strategy_name}")
    
#     # ── 1. Cluster distribution + JSD ──
    
#     vectors_2d = reduce_dimensions(embeddings, keyword, n_components=2, min_dist=0.1)
#     #_, labels = cluster_pipeline(embeddings[keyword], "umap", 50)
#     labels = compute_cluster_labels(embeddings, keyword)
    
#     try:
#     # a. Plot keyword embeddings with time bin coloring
#         visualize_vectors(vectors_2d, keyword, occurrences, strategy_name, save=True)
#     except Exception as e:
#         log.info(e)
#     # b. Plot keyword embeddings with cluster coloring
#     try:
#         visualize_clusters(vectors_2d, labels, keyword)
#     except Exception as e:
#         log.info(e)
#     # c. Get cluster distribution
#     distributions = cluster_distribution(keyword, occurrences, labels, strategy_name)
    
# # d. Plot cluster distribution
#     plot_cluster_distribution(keyword, distributions)
#     texts = get_paradigmatic_texts(embeddings, occurrences, df_paragraphs, keyword, labels)
#     print_paradigmatic_texts(texts, keyword)
# # d. Calculate JSD from cluster distribution -> save
#     jsd_df = jsd_consecutive(distributions, keyword, strategy_name)
#     #jsd_df.to_csv(VIS_OUTPUT_PATH  / f'{keyword}_{strategy_name}_jsd.csv', index=False)
# # e. Plot JSD
#     plot_line(jsd_df, keyword, strategy_name, 'jsd')
#     make_summary(jsd_df, keyword, strategy_name, 'jsd')

#     #apd
#     apd_df = compute_avg_pairwise_distance(embeddings, occurrences, keyword, strategy_name, metric='cosine')
#     plot_avg_pairwise_distance(apd_df, keyword, strategy_name, metric='cosine')
#     summary_df = make_summary(apd_df, keyword, strategy_name, 'apd')

#     return labels, distributions, jsd_df, apd_df




def main():
    
    out_dir = Path("output/rolling")
    log.info(sys.path)
    log.info("=" * 70)
    log.info("  EMBEDDINGS ANALYSIS")
    log.info("=" * 70)
    keywords = ["skin"]
    strategy_name = "10y"
    word = "skin"

    from data_import import df_paragraphs, embeddings, occurrences
    print(len(embeddings[word]))
    labels = compute_cluster_labels(embeddings, word, n_components=UMAP_N_COMPONENTS, n_neighbors=UMAP_N_NEIGHBORS, min_dist=UMAP_MIN_DIST)
    print(len(labels))
    # JSD as of 26/10/2026
    jsd_df = jsd_boundary_permutation(
        occurrences = occurrences,
        labels = labels,
        keyword = word,
        out_dir =out_dir,
        half_window_years = 10,
        step_years  = 1,
        min_tokens  = 10,
        n_perm = 1000,
        ci  = 95.0,
        seed = None,
    )
    jsd_df = jsd_rolling_continuous(
        occurrences=occurrences,
        labels=labels,
        keyword=word,
        out_dir=out_dir,
        window_years=20,
        step_years=5,
        min_tokens=10,
        bootstrap=True,
        n_iter=200,
    )
    print(jsd_df.to_string())
    #token_analysis(df_paragraphs, embeddings, occurrences, keywords, strategy_name)
    apd_df = apd_rolling_continuous(
    embeddings=embeddings,
    occurrences=occurrences,
    keyword=word,
    out_dir=out_dir,
    window_years=20,
    step_years=5,
    min_tokens=10,
    bootstrap=True,
    n_iter=200,
    )
    print(apd_df.to_string())

if __name__ == "__main__":
    
    main()