import numpy as np
import os, pickle
import json
import pandas as pd

from collections import defaultdict

from sklearn.decomposition import PCA
from umap import UMAP
from sklearn.cluster import KMeans  # or HDBSCAN for variable cluster sizes
from hdbscan import HDBSCAN

from scipy.spatial.distance import jensenshannon
from scipy.stats import entropy

import matplotlib.pyplot as plt
import logging, warnings, sys
from pathlib import Path

from utils import CACHE_DIR, DATA_DIR, PARAGRAPHS_PATH, METADATA_PATH, EMBEDDINGS_PATH, OCCURRENCES_PATH
from utils import get_df, load_embeddings, rebucket

VIS_OUTPUT_PATH = Path("out")
#OUT_PATH_D3 = "/Users/julia/ma/code/analysis-2-contextualised-embeddings/d3-vis"

# ═══════════════════════════════════════════════════════════════
#  CONFIG — edit this cell only
# ═══════════════════════════════════════════════════════════════

KEYWORDS = ['fever', 'humour', 'dropsy']     # words to analyse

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

def visualize_vectors(embeddings_2d, keyword, occurrences, strategy_name, save=False):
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
    for i, (passage_id, token_id, doc_id, time_bin) in enumerate(occurrences[keyword]):
        ax.annotate(str(doc_id), (embeddings_2d[i, 0], embeddings_2d[i, 1]),
                    xytext=(3, 3), textcoords='offset points',
                    fontsize=6, alpha=0.5)

    ax.legend(title='Time bin', bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.set_title(keyword)
    plt.tight_layout()

    if save:
        output_path = os.path.join(VIS_OUTPUT_PATH, f"pca_vis_{keyword}.svg")
        plt.savefig(output_path, bbox_inches='tight')
    plt.show()
    
def reduce_dimensions(embeddings, algo='umap', n_components=2, n_neighbors=15, min_dist=0.1, random_state=42):
    """For your BERT token embeddings (768 dimensions): reduce to ~50 dimensions first (PCA or UMAP with higher n_components), 
        cluster there, then project to 2D. 768 dimensions has enough noise that an intermediate reduction helps, and clustering 
        algorithms like KMeans and HDBSCAN struggle with the curse of dimensionality at that scale."""
    log.info(f"Calculating {n_components}d vectors")
    if algo == 'umap':
        reducer = UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=min_dist, random_state=random_state, n_jobs=1)
    elif algo == "pca":
        reducer = PCA(n_components=n_components)
    else:
        print("Choose between UMAP and PCA")
        return False
    
    embeddings_low_d = reducer.fit_transform(embeddings)
    #print(f"Embeddings of shape {embeddings_low_d.shape[1]}")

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

def visualize_clusters(embeddings_2d, labels, keyword):
    """Visualize clusters; needs 2d vectors"""
   
    fig, ax = plt.subplots(figsize=(10, 8))
    
    unique_labels = sorted(set(labels))
    n_clusters = len([l for l in unique_labels if l >= 0])  # exclude outliers
    cmap = plt.get_cmap('tab10', n_clusters)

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
    plt.show()

def cluster_pipeline(embeddings, algorithm="umap", dim=50):
    if algorithm not in ["pca","umap"]:
        print("Choose UMAP or PCA")
        return False
    # 1. Dimension reduction
    embeddings_low_d = reduce_dimensions(embeddings, algorithm, n_components=dim)
    # 2. Cluster
    labels = cluster_hdbscan(embeddings_low_d)
    
    return embeddings_low_d, labels

def analyze_clusters(labels, embeddings_2d, keyword, occurrences_with_bin, n_top_words=None):
    """
    Parameters:
        labels:        list/array of cluster labels (int, -1 = outlier)
        embeddings_2d: np.array of shape (n_items, 2)
        time_bins:     list/array of time bin per item
    
    Returns:
        centroids:     dict {cluster_id -> (x, y)}
        distributions: DataFrame (time_bins x clusters), normalized
        jsd_matrix:    DataFrame (time_bins x time_bins) of JSD values
    """
    time_bins = [occ[3] for occ in occurrences_with_bin[keyword]]
    df = pd.DataFrame({
        'label':    labels,
        'x':        embeddings_2d[:, 0],
        'y':        embeddings_2d[:, 1],
        'time_bin': time_bins
    })


    # ── a) Centroids per cluster ──────────────────────────────
    centroids = {}
    for label, group in df[df['label'] != -1].groupby('label'):
        centroids[label] = (group['x'].mean(), group['y'].mean())

    # ── b) Cluster distribution per time bin ─────────────────
    pivot = df[df['label'] != -1].pivot_table(
        index='time_bin', columns='label',
        aggfunc='size', fill_value=0
    )
    # Normalize rows to get proportions
    distributions = pivot.div(pivot.sum(axis=1), axis=0)

    # ── c) JSD between time bin distributions ────────────────
    bins = distributions.index.tolist()
    n = len(bins)
    jsd_matrix = pd.DataFrame(np.zeros((n, n)), index=bins, columns=bins)

    for i, bin_i in enumerate(bins):
        for j, bin_j in enumerate(bins):
            if i == j:
                jsd_matrix.loc[bin_i, bin_j] = 0.0
            elif i < j:
                p = distributions.loc[bin_i].values
                q = distributions.loc[bin_j].values
                jsd = jensenshannon(p, q, base=2)  # base=2 -> range [0,1]
                jsd_matrix.loc[bin_i, bin_j] = jsd
                jsd_matrix.loc[bin_j, bin_i] = jsd  # symmetric
    
    print("Centroids:")
    for label, (x, y) in centroids.items():
        print(f"  Cluster {label}: ({x:.3f}, {y:.3f})")

    print("\nCluster distributions per time bin:")
    print(distributions.round(3))

    print("\nJSD matrix:")
    print(jsd_matrix.round(3))

    return centroids, pivot, distributions, jsd_matrix

def plot_cluster_distribution(keyword, distributions):
    """
    Parameters:
        distributions: DataFrame (time_bins x clusters) — normalized or raw counts
    """
    log.info("Plotting cluster distibution...")
    fig, ax = plt.subplots(figsize=(12, 6))

    bins    = distributions.index.tolist()
    clusters = distributions.columns.tolist()
    x       = np.arange(len(bins))

    # Color palette — one per cluster
    cmap    = plt.get_cmap('tab20', len(clusters))
    colors  = [cmap(i) for i in range(len(clusters))]

    bottom  = np.zeros(len(bins))

    for i, cluster in enumerate(clusters):
        values = distributions[cluster].values
        ax.bar(x, values, bottom=bottom,
               color=colors[i], label=f'Cluster {cluster}',
               edgecolor='none', width=0.6)
        bottom += values

    ax.set_xticks(x)
    ax.set_xticklabels(bins, rotation=45, ha='right')
    ax.set_xlabel('Time Bin')
    ax.set_ylabel('Proportion' if distributions.values.max() <= 1 else 'Count')
    title=f'Word usage of "{keyword}" over time'
    ax.set_title(title)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title='Cluster')
    plt.savefig(f"out/cluster_distribution_{keyword}.svg")
    plt.savefig(f"out/cluster_distribution_{keyword}.png")
    plt.tight_layout()
    plt.show()

# ═══════════════════════════════════════════════════════════════
#  Cluster distribution across frames + JSD between consecutive frames
# ═══════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════
#  Cluster labels — UMAP + HDBSCAN, computed once per keyword on its
#  FULL embedding set (independent of time-binning strategy), then
#  re-bucketed by whichever strategy is active for distribution analysis.
#  Cached to disk so re-runs and notebook restarts don't recompute.
# ═══════════════════════════════════════════════════════════════



def compute_cluster_labels(embeddings, word, force=False):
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
            n_components=min(UMAP_N_COMPONENTS, len(vecs) - 2),
            n_neighbors=min(UMAP_N_NEIGHBORS, len(vecs) - 1),
            min_dist=UMAP_MIN_DIST,
            metric=UMAP_METRIC,
            random_state=RANDOM_STATE
        )
        reduced = reducer.fit_transform(vecs)

        clusterer = HDBSCAN(
            min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE,
            min_samples=HDBSCAN_MIN_SAMPLES,
            metric='euclidean'
        )
        labels = clusterer.fit_predict(reduced)

    
    return labels



def cluster_distribution(word, occurrences, labels, strategy_name):
    """
    Returns:
        distributions: DataFrame (frame x cluster), normalized rows
    """
    log.info("Computing cluster distributions...")
    #labels = np.array(cluster_labels[word])
    frames = rebucket(word, occurrences, strategy_name)

    df = pd.DataFrame({'frame': frames, 'label': labels})
    df = df[df['label'] != -1]  # drop outliers from distribution

    pivot = df.pivot_table(index='frame', columns='label', aggfunc='size', fill_value=0)
    distributions = pivot.div(pivot.sum(axis=1), axis=0)
    return distributions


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
    jsd_df.to_csv(VIS_OUTPUT_PATH  / f'{keyword}_{strategy_name}_jsd.csv', index=False)
    return jsd_df
    
def plot_line(df, x_label_col, y_col, keyword, strategy_name, ylabel, save=True):
    fig, ax = plt.subplots(figsize=(10, 4))
    labels = [f"{r[0]}→{r[1]}" for r in zip(df['frame_from'], df['frame_to'])]
    ax.plot(labels, df[y_col], marker='o', color='#c8763a')
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_ylabel(ylabel)
    title = f'JSD between consecutive frames — "{keyword}" ({strategy_name}) '
    out_path = VIS_OUTPUT_PATH  / f'{keyword}_{strategy_name}_jsd.png'
    ax.set_title(title)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save:
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.show()

def make_summary(jsd_df, keyword, strategy_name, metric):
    summary_rows = []
    for _, row in jsd_df.iterrows():
            summary_rows.append({
                'keyword': keyword, 'strategy': strategy_name,
                'frame_from': row['frame_from'], 'frame_to': row['frame_to'],
                'metric': metric, 'value': row[metric]
            })
    summary_df = pd.DataFrame(summary_rows)
    summary_path = VIS_OUTPUT_PATH / 'summary_jsd_prt_all_keywords.csv'
    summary_df.to_csv(summary_path, index=False)
    print(f"Summary saved to {summary_path} ({len(summary_df)} rows)")
    return summary_df
    
    


def main():
    
    
    log.info(sys.path)
    log.info("=" * 70)
    log.info("  EMBEDDINGS ANALYSIS")
    log.info("=" * 70)
    df = get_df()
    embeddings, occurrences = load_embeddings(df, combined=False)
    
    keywords = ["humours"]
    strategy_name = "5y"
    for keyword in keywords:
        log.info(f"Keyword {keyword} strategy {strategy_name}")
        keyword_embeddings = get_vectors(embeddings, keyword)
        # ── 1. Cluster distribution + JSD ──
        #time_bins = rebucket(keyword, occurrences, strategy_name)
        vectors_2d = reduce_dimensions(keyword_embeddings, algo='umap', n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
        labels = compute_cluster_labels(embeddings, keyword)
        # a. Plot keyword embeddings with time bin coloring
        visualize_vectors(vectors_2d, keyword, occurrences, strategy_name, save=True)
        # b. Plot keyword embeddings with cluster coloring
        #visualize_clusters(vectors_2d, labels, keyword)
        # c. Get cluster distribution
        # distributions = cluster_distribution(keyword, occurrences, labels, strategy_name)
        # if distributions.empty or len(distributions) < 2:
        #     print(f"  Not enough frames with cluster data — skipping cluster analysis")
        # else:
        # # d. Plot cluster distribution
        #     plot_cluster_distribution(keyword, distributions)
        # # d. Calculate JSD from cluster distribution -> save
        #     jsd_df = jsd_consecutive(distributions, keyword, strategy_name)
        #     #jsd_df.to_csv(VIS_OUTPUT_PATH  / f'{keyword}_{strategy_name}_jsd.csv', index=False)
        # # e. Plot JSD
        #     plot_line(jsd_df, 'frame_from', 'jsd',keyword, strategy_name, 'JSD', True)
        #     make_summary(jsd_df, keyword, strategy_name, 'jsd')
        

if __name__ == "__main__":
    
    main()