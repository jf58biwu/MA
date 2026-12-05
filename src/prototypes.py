"""
Word prototypes and nearest neighbors from contextualised word embeddings.

For one time-binning strategy, the embeddings of each word are averaged per
time frame into prototype vectors (frames with too few occurrences are
skipped). For every frame, the words are then ranked by the cosine similarity
of their prototypes, and the most similar words are stored as nearest
neighbors. Prototypes and neighbors are cached as pickle files in
EMBEDDINGS_DIR. The neighbors of a single word can be exported as CSV tables
(long format and one neighbor/similarity column pair per time bin).
"""

import pickle
import numpy as np
import pandas as pd
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from sklearn.metrics.pairwise import cosine_similarity
from data_import import get_df, load_embeddings
from utils import rebucket, log
from config import EMBEDDINGS_DIR

# word -> token embeddings
Embeddings = Dict[str, List[np.ndarray]]
# word -> [(passage_id, token_id, doc_id, date_string), ...], parallel to Embeddings
Occurrences = Dict[str, List[tuple]]
# word -> {time frame -> prototype vector}
Prototypes = Dict[str, Dict[Any, np.ndarray]]
# word -> {time frame -> [(neighbor word, cosine similarity), ...]}
Neighbors = Dict[str, Dict[Any, List[Tuple[str, float]]]]

MIN_OCC_PER_FRAME = 5     # minimum occurrences to compute a reliable prototype
TOP_N_NEIGHBORS   = 20 

def compute_word_prototypes(
    embeddings: Embeddings,
    occurrences: Occurrences,
    word: str,
    strategy_name: str,
    min_occ: int = MIN_OCC_PER_FRAME,
) -> Dict[Any, np.ndarray]:
    """
    Mean embedding (prototype) of one word per time frame. Each occurrence is
    assigned to a frame by rebucket under the given strategy; frames with
    fewer than min_occ occurrences are left out.

    Returns:
        dict { frame -> prototype vector }
    """

    vecs   = np.array(embeddings[word])
    frames = rebucket(word, occurrences, strategy_name)

    protos = {}
    for frame in sorted(set(frames)):
        mask = frames == frame
        if mask.sum() >= min_occ:
            protos[frame] = vecs[mask].mean(axis=0)

    
    return protos

def compute_all_prototypes(
    embeddings: Embeddings,
    occurrences: Occurrences,
    strategy_name: str,
    min_occ: int = MIN_OCC_PER_FRAME,
) -> Prototypes:
    """
    Prototypes (compute_word_prototypes) of every word in `embeddings`, keyed
    by word and frame. Words without any frame that reaches min_occ are
    omitted.

    If prototypes_{strategy_name}.pkl exists in EMBEDDINGS_DIR, it is loaded
    and returned as it is (an error while reading it leads to recomputation).
    Otherwise the prototypes are computed and written to that file.
    """
    out_path = EMBEDDINGS_DIR / f"prototypes_{strategy_name}.pkl"
    try:
        with open(out_path, "rb") as f:
            prototypes = pickle.load(f)
            log.info(f"Loaded prototypes for {len(prototypes)} word from {out_path}")
    except Exception as e:
        log.info("No prototypes found, computing prototypes...")
        start = time.time()
        log.info(f"Computing prototypes for {len(embeddings)} words")
        prototypes = {}
        for word in embeddings.keys():
            word_prototypes = compute_word_prototypes(embeddings, occurrences, word, strategy_name, min_occ=min_occ)
            if len(word_prototypes) > 0:
                prototypes[word] = word_prototypes
        elapsed = time.time() - start
        print(f"Elapsed: {elapsed}")
        print(f"Computed {len(prototypes)} prototypes")

        with open(out_path, 'wb') as f:
            pickle.dump(prototypes, f)
        log.info(f"Saved to {out_path}")
    return prototypes

def nearest_prototype_neighbors(
    prototypes: Prototypes,
    strategy_name: str,
    top_n: int = 10,
) -> Neighbors:
    """
    For each time bin, rank all words that have a prototype in that bin by the
    cosine similarity between their prototype vectors, and keep for each word
    the top_n most similar other words. Bins with fewer than two words are
    skipped, so a word only has neighbors for bins in which it has a prototype.

    If neighbors_{strategy_name}.pkl exists in EMBEDDINGS_DIR, it is loaded
    and returned as it is (an error while reading it leads to recomputation).
    Otherwise the neighbors are computed and written to that file.

    Returns:
        neighbors: dict { word -> { time_bin -> [(neighbor_word, similarity), ...] } }
    """
    out_path = EMBEDDINGS_DIR / f"neighbors_{strategy_name}.pkl"
    try:
        with open(out_path, 'rb') as f:
            neighbors = pickle.load(f)
        print(f"Loaded neighbors for {len(neighbors)} prototypes")
    except Exception as e:
        print(f"No neighbors found at {out_path}. Computing neighbors...")
        start = time.time()
        neighbors = {}

        # Get all time bins
        all_bins = sorted(set(
            tb for word_bins in prototypes.values() for tb in word_bins
        ))

        for time_bin in all_bins:
            print(time_bin)
            # Collect all words that have a prototype for this bin
            bin_words  = [w for w, bins in prototypes.items() if time_bin in bins]
            
            bin_vecs   = np.array([prototypes[w][time_bin] for w in bin_words])

            if len(bin_words) < 2:
                continue

            # Pairwise cosine similarity
            sims = cosine_similarity(bin_vecs)

            for i, word in enumerate(bin_words):
                if word not in neighbors:
                    neighbors[word] = {}

                # Sort by similarity, exclude self (diagonal)
                ranked = sorted(
                    [(bin_words[j], sims[i, j]) for j in range(len(bin_words)) if j != i],
                    key=lambda x: x[1],
                    reverse=True
                )
                neighbors[word][time_bin] = ranked[:top_n]

        elapsed = time.time() - start
        print(f"Elapsed: {timedelta(seconds=int(elapsed))}")

        print(f"Computed neighbors for {len(neighbors)} prototypes")
        
        with open(out_path, 'wb') as f:
            pickle.dump(neighbors, f)
    
    return neighbors

def get_neighbors(
    neighbors: Neighbors,
    word: str,
    strategy_name: str,
    top_n: int,
    out_dir: Optional[Union[str, Path]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Neighbors of one word as tables. The long table has one row per time bin
    and neighbor rank (up to top_n per bin) with the columns time_bin, rank,
    neighbor and cosine_sim; the wide table is built from it by
    make_pivot_neighbors. If out_dir is given, the long table is written to
    {word}_{strategy_name}_nearest_neighbors.csv (and the wide table by
    make_pivot_neighbors).

    Returns (nn_df, pivot_df): the long and the wide table.
    """
    log.info(f"Getting neighbors for {word}, {strategy_name}")
    rows = []
    for time_bin, nbs in neighbors[word].items():
        for rank, (neighbor, sim) in enumerate(nbs[:top_n], start=1):
            rows.append({'time_bin': time_bin, 'rank': rank, 'neighbor': neighbor, 'cosine_sim': sim})
    
    nn_df = pd.DataFrame(rows)
    pivot_df = make_pivot_neighbors(nn_df, word, strategy_name, out_dir)
    if out_dir:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f'{word}_{strategy_name}_nearest_neighbors.csv'
        nn_df.to_csv(out_path, index=False)
        log.info(f"Written nearest neighbors to {out_path}")

    return nn_df, pivot_df

def make_pivot_neighbors(
    nn_df: pd.DataFrame,
    word: str,
    strategy_name: str,
    out_dir: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """
    Reshape the long neighbor table (columns time_bin, rank, neighbor,
    cosine_sim) into a wide table: one row per rank and, for each time bin, a
    'neighbor' column followed by a 'cosine_sim' column (rounded to three
    decimals). If out_dir is given, the table is written to
    {word}_{strategy_name}_nearest_neighbors_by_bin.csv.
    """
    pivot_df = nn_df.pivot(index='rank', columns='time_bin', values=['neighbor', 'cosine_sim'])

    # Round cosine_sim values
    pivot_df['cosine_sim'] = pivot_df['cosine_sim'].astype("float").round(3)

    # Interleave columns so each time_bin has neighbor then cosine_sim side by side
    pivot_df = pivot_df.swaplevel(axis=1).sort_index(axis=1, sort_remaining=False)
    pivot_df.columns.name = None

    if out_dir:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f'{word}_{strategy_name}_nearest_neighbors_by_bin.csv'
        pivot_df.to_csv(out_path, index=False)
        log.info(f"Written nearest neighbors by time bin to {out_path}")
    return pivot_df


def main() -> None:
    strategy_name = "10y"
    df = get_df()
    embeddings, occurrences = load_embeddings(df, combined=True)
    all_prototypes =  compute_all_prototypes(embeddings, occurrences, strategy_name, min_occ=10)
    neighbors = nearest_prototype_neighbors(all_prototypes, strategy_name, top_n=50)

if __name__ == "__main__":
    main()