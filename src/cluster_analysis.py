"""
cluster_analysis.py

Usage-cluster analysis of one keyword's token embeddings: reduce the
embeddings (UMAP/PCA), cluster them (K-Means or HDBSCAN), compute cluster distribution
per time bin, extract the passages closest to each cluster's mean embedding
for manual cluster identification, and plot the results.

Run:  python cluster_analysis.py <keyword>
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from hdbscan import HDBSCAN
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from umap import UMAP

from data_import import get_df, load_embeddings
from plotting_new import plot_cluster_distribution, visualize_embeddings_time_clusters
from utils import log, rebucket
from config import BASE_DATA_DIR

# word -> token embeddings
Embeddings = Dict[str, List[np.ndarray]]
# word -> [(passage_id, token_id, doc_id, date_string), ...], parallel to Embeddings
Occurrences = Dict[str, List[tuple]]

# --- Clustering --------------------------------------------------------------
UMAP_N_COMPONENTS        = 20
UMAP_N_NEIGHBORS         = 15
UMAP_MIN_DIST            = 0.0
UMAP_METRIC              = 'cosine'
HDBSCAN_MIN_CLUSTER_SIZE = 10
HDBSCAN_MIN_SAMPLES      = 5
RANDOM_STATE             = 42
KMEANS_N_CLUSTERS        = 10     # default if a keyword has no entry in the clusters file

# --- Settings of the script run (used in main) ------------------------------
STRATEGY_NAME           = "10y"                        # time-bin strategy (see utils.rebucket)
OUT_DIR                 = Path("test")
CLUSTERS_JSON           = Path(BASE_DATA_DIR / "raw" / "clusters.json")   # cluster names per keyword
USE_HDBSCAN             = False                        # False: K-Means
COMBINED_EMBEDDINGS     = True                         # passed to load_embeddings
PROJECTION_N_COMPONENTS = 2                            # dimensions of the plotted projection
PROJECTION_MIN_DIST     = 0.1
PROJECTION_METRIC       = 'euclidean'

def reduce_dimensions(
    embeddings: Embeddings,
    keyword: str,
    algo: str = 'umap',
    n_components: int = UMAP_N_COMPONENTS,
    n_neighbors: int = UMAP_N_NEIGHBORS,
    min_dist: float = UMAP_MIN_DIST,
    metric: str = PROJECTION_METRIC,
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    """
    Reduce the token embeddings of `keyword` to `n_components` dimensions with
    UMAP (using `metric`) or PCA. Returns an array of shape
    (n_tokens, n_components). Raises ValueError for an unknown `algo`.
    """
    log.info(f"Calculating {n_components}d vectors")
    vecs = np.array(embeddings[keyword])
    if algo == 'umap':
        reducer = UMAP(n_components=n_components, n_neighbors=n_neighbors,
                       min_dist=min_dist, metric=metric,
                       random_state=random_state, n_jobs=1)
    elif algo == 'pca':
        reducer = PCA(n_components=n_components)
    else:
        raise ValueError(f"Unknown algo '{algo}': choose 'umap' or 'pca'.")

    embeddings_low_d = reducer.fit_transform(vecs)
    log.info(f"Embeddings of shape {embeddings_low_d.shape}")

    return embeddings_low_d


def compute_cluster_labels(
    embeddings: Embeddings,
    word: str,
    n_components: int = UMAP_N_COMPONENTS,
    n_neighbors: int = UMAP_N_NEIGHBORS,
    min_dist: float = UMAP_MIN_DIST,
    use_hdbscan: bool = False,
    kmeans_n_clusters: int = KMEANS_N_CLUSTERS,
) -> np.ndarray:
    """
    Cluster the token embeddings of `word`: UMAP reduction, then HDBSCAN
    (use_hdbscan=True) or K-Means with `kmeans_n_clusters` clusters.
    Returns one label per token, in the order of embeddings[word];
    -1 marks outliers (all tokens, if the word has too few occurrences).
    """
    log.info("Computing cluster labels...")

    vecs = np.array(embeddings[word])

    # Minimum number of tokens needed to cluster at all: twice the HDBSCAN
    # cluster size, and for K-Means at least one token per cluster.
    min_tokens = HDBSCAN_MIN_CLUSTER_SIZE * 2
    if not use_hdbscan:
        min_tokens = max(min_tokens, kmeans_n_clusters)

    if len(vecs) < min_tokens:
        # Too few occurrences to cluster meaningfully — everything is an outlier
        return np.full(len(vecs), -1)

    reducer = UMAP(
        n_components=min(n_components, len(vecs) - 2),
        n_neighbors=min(n_neighbors, len(vecs) - 1),
        min_dist=min_dist,
        metric=UMAP_METRIC,
        random_state=RANDOM_STATE
    )
    reduced = reducer.fit_transform(vecs)

    if use_hdbscan:
        clusterer = HDBSCAN(
            min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE,
            min_samples=HDBSCAN_MIN_SAMPLES,
            metric='euclidean'
        )
        labels = clusterer.fit_predict(reduced)
        log.info("Labels for HDBSCAN")
    else:
        clusterer = KMeans(n_clusters=kmeans_n_clusters, random_state=RANDOM_STATE)
        labels = clusterer.fit_predict(reduced)
        log.info(f"Labels for K-Means with n={kmeans_n_clusters}")

    return labels


def cluster_distribution(
    word: str,
    occurrences: Occurrences,
    labels: np.ndarray,
    strategy_name: str,
    plot: bool = True,
    out_dir: Path = Path(),
    cluster_names: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Count the tokens of each cluster per time frame, save both tables as CSV
    and optionally plot the distribution.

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
    pivot['total'] = pivot.sum(axis=1)
    pivot.loc['total'] = pivot.sum()

    grand_total = float(pivot.loc['total', 'total'])

    # Cast to float BEFORE adding a row of proportions, then round that row
    # to 3 decimals.
    pivot = pivot.astype(float)
    pivot.loc['relative'] = (pivot.loc['total'] / grand_total).round(3)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # '%.10g' writes whole numbers without '.0' and keeps the 3 decimals.
    pivot.to_csv(out_dir / f'{word}_{strategy_name}_cluster_counts.csv',
                 index=True, index_label='frame', float_format='%.10g')
    distributions.to_csv(out_dir / f'{word}_{strategy_name}_cluster_distribution.csv',
                         index=True, index_label='frame')

    if plot:
        plot_cluster_distribution(word, distributions, out_dir=out_dir, cluster_names=cluster_names)

    return pivot, distributions


def get_paradigmatic_texts(
    embeddings: Embeddings,
    occurrences: Occurrences,
    df: pd.DataFrame,
    keyword: str,
    labels: np.ndarray,
    top_n: int = 5,
) -> Tuple[Dict[int, List[dict]], pd.DataFrame]:
    """
    For each cluster, find the `top_n` passages whose token embedding is
    closest (cosine) to the mean of the cluster's embeddings in the original
    embedding space. `df` needs the columns 'p_id' and 'text'. Returns the
    passages per cluster and the same data as one DataFrame.
    """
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

        # Mean embedding of the cluster (original space)
        centroid = cluster_vecs.mean(axis=0)

        # Cosine similarity of each embedding to the mean
        sims = cosine_similarity(cluster_vecs, centroid.reshape(1, -1)).flatten()

        # Get top_n closest to the mean
        top_indices = np.argsort(sims)[::-1][:top_n]

        paradigmatic = []
        for idx in top_indices:
            passage_id = cluster_occ[idx][0]
            token_id   = cluster_occ[idx][1]
            text       = doc_text.get(passage_id, '')
            paradigmatic.append({
                'cluster_id': cluster_id,
                'passage_id': passage_id,
                'token_id':   token_id,
                'text':       text,
                'similarity': float(sims[idx])
            })

        results[cluster_id] = paradigmatic

    texts_df = paradigmatic_to_df(results)

    return results, texts_df


def paradigmatic_to_df(texts: Dict[int, List[dict]]) -> pd.DataFrame:
    """Flatten the per-cluster passage lists into one DataFrame (one row per
    passage; each item already carries its 'cluster_id')."""
    rows = [item for items in texts.values() for item in items]
    return pd.DataFrame(rows)


def main(keyword: str) -> None:
    """Run the cluster analysis for one keyword: load the data, project to 2D,
    cluster (K-Means with the number of clusters from the clusters file, else
    the default), plot the embeddings and save and plot the cluster
    distribution per time bin."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(CLUSTERS_JSON, encoding="utf-8") as f:
        clusters = json.load(f)
    cluster_names = clusters.get(keyword, {}).get("cluster_names") or None
    if cluster_names:
        n_clusters = len(cluster_names)
    else:
        n_clusters = KMEANS_N_CLUSTERS
        log.warning(f"No cluster names for '{keyword}' in {CLUSTERS_JSON}; "
                    f"using K-Means with n={n_clusters}.")

    df_paragraphs = get_df()
    embeddings, occurrences = load_embeddings(df_paragraphs, combined=COMBINED_EMBEDDINGS)
    vectors_2d = reduce_dimensions(embeddings, keyword,
                                   n_components=PROJECTION_N_COMPONENTS,
                                   min_dist=PROJECTION_MIN_DIST,
                                   metric=PROJECTION_METRIC)

    labels = compute_cluster_labels(embeddings, keyword, use_hdbscan=USE_HDBSCAN,
                                    kmeans_n_clusters=n_clusters)

    try:
        visualize_embeddings_time_clusters(vectors_2d, labels, keyword, occurrences,
                                           STRATEGY_NAME, out_dir=OUT_DIR,
                                           cluster_names=cluster_names, cluster_legend=True)
    except Exception:
        # Log the full traceback, but carry on with the distribution below
        log.exception("Embedding plot failed")

    cluster_distribution(keyword, occurrences, labels, STRATEGY_NAME, plot=True,
                         out_dir=OUT_DIR, cluster_names=cluster_names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Usage-cluster analysis of one keyword.")
    parser.add_argument("keyword", help="the word to analyse")
    main(parser.parse_args().keyword)
