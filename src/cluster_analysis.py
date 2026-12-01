import numpy as np
import re, json
import pandas as pd
from pathlib import Path
import sys

from sklearn.decomposition import PCA
from umap import UMAP
from sklearn.cluster import KMeans  
from sklearn.metrics.pairwise import cosine_similarity
from hdbscan import HDBSCAN

from plotting_new import plot_cluster_distribution, visualize_embeddings_time_clusters
from data_import import get_df, load_embeddings
from utils import log, rebucket
from config import OUT_DIR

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
    
    #print_paradigmatic_texts(results, keyword, window=20)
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

def main(keyword):
    
    strategy_name = "10y"
    out_dir = Path("test")
    with open("data/raw/clusters.json", encoding="utf-8") as f:
        clusters = json.load(f)
    cluster_names    = clusters[keyword]["cluster_names"] if keyword in clusters else []
    num_clusters    = len(cluster_names)
    df_paragraphs = get_df()
    embeddings, occurrences = load_embeddings(df_paragraphs, combined=True)
    vectors_2d = reduce_dimensions(embeddings, keyword, n_components=2, min_dist=0.1)

    labels = compute_cluster_labels(embeddings, keyword, hdbscan=False, kmeans_n_clusters = num_clusters)
   
    try:
        visualize_embeddings_time_clusters(vectors_2d, labels, keyword, occurrences, strategy_name, out_dir=out_dir, cluster_names=cluster_names, cluster_legend=True)
    except Exception as e:
        log.info(e)
    
    
    pivot, distributions = cluster_distribution(keyword, occurrences, labels, strategy_name, plot=True, out_dir = out_dir, cluster_names=cluster_names)
   

if __name__ == "__main__":
    
    main(sys.argv[1])