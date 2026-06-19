import pickle
import numpy as np
import pandas as pd
from itertools import combinations
import time
from datetime import timedelta


import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity

from utils import get_df, load_embeddings, rebucket, get_time_bin, log, make_summary
from utils import CACHE_DIR, OUT_DIR, EMBEDDINGS_DIR


MIN_OCC_PER_FRAME = 5     # minimum occurrences to compute a reliable prototype
TOP_N_NEIGHBORS   = 20 

def prototype_cache_path(word, strategy_name):
    return CACHE_DIR / f'prototypes_{word}_{strategy_name}.pkl'

def compute_word_prototypes(embeddings, occurrences, word, strategy_name, min_occ=MIN_OCC_PER_FRAME, force=False):
    """
    Mean prototype vector per frame for one word under one strategy.
    Cached on disk; pass force=True to recompute.

    Returns:
        dict { frame -> np.array(768,) }
    """
    cache_path = prototype_cache_path(word, strategy_name)
    if cache_path.exists() and not force:
        with open(cache_path, 'rb') as f:
            return pickle.load(f)

    vecs   = np.array(embeddings[word])
    frames = rebucket(word, occurrences, strategy_name)

    protos = {}
    for frame in sorted(set(frames)):
        mask = frames == frame
        if mask.sum() >= min_occ:
            protos[frame] = vecs[mask].mean(axis=0)

    # with open(cache_path, 'wb') as f:
    #     pickle.dump(protos, f)
    #log.info(f"Computed prototypes for word {word} for {len(protos)} time frames")
    return protos

def compute_all_prototypes(embeddings, occurrences, strategy_name, min_occ=MIN_OCC_PER_FRAME):
    """Prototypes for every word in `words`, keyed by (word, frame)."""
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
            prototypes[word] = compute_word_prototypes(embeddings, occurrences, word, strategy_name, min_occ=min_occ)
        elapsed = time.time() - start
        print(f"Elapsed: {elapsed}")
        print(f"Computed {len(prototypes)} prototypes")

        with open(out_path, 'wb') as f:
            pickle.dump(prototypes, f)
        log.info(f"Saved to {out_path}")
    return prototypes

def nearest_prototype_neighbors(prototypes, strategy_name, top_n=10):
    """
    For each word and time bin, find most similar other words
    by cosine similarity between prototype vectors.
    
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
        
        with open(out_path, 'wb') as f:
            pickle.dump(neighbors, f)
    
    return neighbors

def get_neighbors(neighbors, word, strategy_name, top_n):
    log.info(f"Getting neighbors for {word}, {strategy_name}")
    rows = []
    for time_bin, nbs in neighbors[word].items():
        for rank, (neighbor, sim) in enumerate(nbs[:top_n], start=1):
            rows.append({'time_bin': time_bin, 'rank': rank, 'neighbor': neighbor, 'cosine_sim': sim})
    
    nn_df = pd.DataFrame(rows)
    out_path = OUT_DIR / f'{word}_{strategy_name}_nearest_neighbors.csv'
    nn_df.to_csv(out_path, index=False)
    log.info(f"Written nearest neighbors to {out_path}")
    return nn_df


# def nearest_neighbors_per_frame(all_prototypes, word, strategy_name, top_n=TOP_N_NEIGHBORS):
#     """
#     For each frame where `word` has a prototype, rank all `candidate_words`
#     (excluding itself) by cosine similarity of their same-frame prototype.

#     Returns: DataFrame [frame, rank, neighbor, cosine_sim]
#     """
#     neighbors = {}
#     rows = []
#     for frame, vec1 in all_prototypes[word].items():
#         scored = []
#         for w2, frame_protos in all_prototypes.items():
#             if w2 == word:
#                 continue
#             vec2 = frame_protos.get(frame)
#             if vec2 is None:
#                 continue
#             sim = cosine_similarity(vec1.reshape(1, -1), vec2.reshape(1, -1))[0][0]
#             scored.append((w2, sim))
        
#         scored.sort(key=lambda x: x[1], reverse=True)
#         neighbors[frame] = []
#         for rank, (neighbor, sim) in enumerate(scored[:top_n], start=1):
#             rows.append({'frame': frame, 'rank': rank, 'neighbor': neighbor, 'cosine_sim': sim})
#             neighbors[frame].append((rank, neighbor, sim))
    
#     nn_df = pd.DataFrame(rows)
#     out_path = OUT_DIR / f'{word}_{strategy_name}_nearest_neighbors.csv'
#     nn_df.to_csv(out_path, index=False)
#     return neighbors



# ═══════════════════════════════════════════════════════════════
#  PRT — inverted cosine similarity between prototypes
# ═══════════════════════════════════════════════════════════════

def prt_consecutive(prototypes, keyword, strategy_name):
    """
    PRT = 1 - cosine_similarity between each pair of consecutive frame prototypes.
    Returns: DataFrame with columns ['frame_from', 'frame_to', 'prt']
    """
    frames = sorted(prototypes.keys())
    rows = []
    for f1, f2 in zip(frames[:-1], frames[1:]):
        sim = cosine_similarity(
            prototypes[f1].reshape(1, -1),
            prototypes[f2].reshape(1, -1)
        )[0][0]
        rows.append({'frame_from': f1, 'frame_to': f2, 'prt': 1 / sim})
    
    prt_df = pd.DataFrame(rows)
    out_path = OUT_DIR / f'{keyword}_{strategy_name}_prt.csv'
    prt_df.to_csv(out_path, index=False)
    log.info(f"Written to data to {out_path}")
    return prt_df

def plot_line(df, keyword, strategy_name, x_label_col, y_col,ylabel, save=True):
    fig, ax = plt.subplots(figsize=(10, 4))
    labels = [f"{r[0]}→{r[1]}" for r in zip(df['frame_from'], df['frame_to'])]
    ax.plot(labels, df[y_col], marker='o', color='#c8763a')
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_ylabel(ylabel)
    title = f'PRT between consecutive frames — "{keyword}" ({strategy_name})'
    ax.set_title(title)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    
    out_path = OUT_DIR / f'{keyword}_{strategy_name}_prt.png'
    if save:
        
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        log.info(f"Saved figure to {out_path}")
    plt.show()


def prt_matrix(prototypes):
    """
    Full pairwise PRT matrix across all frames (for heatmap).
    Returns: DataFrame (frame x frame)
    """
    frames = sorted(prototypes.keys())
    mat = pd.DataFrame(np.zeros((len(frames), len(frames))), index=frames, columns=frames)
    for f1, f2 in combinations(frames, 2):
        sim = cosine_similarity(
            prototypes[f1].reshape(1, -1),
            prototypes[f2].reshape(1, -1)
        )[0][0]
        prt = 1 / sim
        mat.loc[f1, f2] = prt
        mat.loc[f2, f1] = prt
    return mat

def plot_prt_heatmap(mat, word, strategy_name, save=True):
    fig, ax = plt.subplots(figsize=(max(6, len(mat)*0.8), max(5, len(mat)*0.7)))
    im = ax.imshow(mat.values, cmap='YlOrRd', vmin=0, vmax=mat.values.max() or 1)
    ax.set_xticks(range(len(mat.columns))); ax.set_xticklabels(mat.columns, rotation=45, ha='right')
    ax.set_yticks(range(len(mat.index)));   ax.set_yticklabels(mat.index)
    for i in range(len(mat.index)):
        for j in range(len(mat.columns)):
            ax.text(j, i, f'{mat.values[i,j]:.2f}', ha='center', va='center', fontsize=7,
                     color='white' if mat.values[i,j] > mat.values.max()*0.5 else 'black')
    plt.colorbar(im, ax=ax, label='PRT (1 / cosine sim)')
    ax.set_title(f'PRT heatmap — "{word}" ({strategy_name})')
    plt.tight_layout()
    if save:
        plt.savefig(OUT_DIR / f'{word}_{strategy_name}_prt_heatmap.png', dpi=150, bbox_inches='tight')
    plt.show()

def compare_keywords(summary_df, strategy, keywords):
    fig, ax = plt.subplots(figsize=(10, 5))
    subset = summary_df[(summary_df['strategy'] == strategy) & (summary_df['metric'] == 'prt')]

    # Establish a single shared, sorted x-axis across all keywords first
    all_frames = sorted(subset['frame_from'].unique())
    print(all_frames)
    x_pos = {frame: i for i, frame in enumerate(all_frames)}

    for kw in keywords:
        kw_data = subset[subset['keyword'] == kw].sort_values('frame_from')
        if kw_data.empty:
            continue
        xs = [x_pos[f] for f in kw_data['frame_from']]
        ax.plot(xs, kw_data['value'], marker='o', label=kw)

    ax.set_xticks(range(len(all_frames)))
    ax.set_xticklabels(all_frames, rotation=45, ha='right')
    ax.set_xlabel('Frame start')
    ax.set_ylabel('PRT (1 / cosine sim)')
    ax.set_title(f'PRT trajectories — strategy: {strategy}')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / f'comparison_prt_{strategy}.png', dpi=150, bbox_inches='tight')
    plt.show()

def main():
    keywords = ["humours", "skin", "blood"]
    strategy_name = "5y"
    df = get_df()
    embeddings, occurrences = load_embeddings(df, combined=True)
    all_prototypes =  compute_all_prototypes(embeddings, occurrences, strategy_name, min_occ=10)
    neighbors = nearest_prototype_neighbors(all_prototypes, strategy_name, top_n=50)
        
    for word in keywords:
        prototypes = all_prototypes[word]
        
        if len(prototypes) < 2:
            print(f"  Not enough frames with prototypes — skipping prototype analysis")
        else:

            prt_df = prt_consecutive(prototypes, word, strategy_name)
            
            plot_line(prt_df, word, strategy_name,'frame_from', 'prt','PRT (1 / cosine sim)')

            summary_df = make_summary(prt_df, word, strategy_name, 'prt')

            mat = prt_matrix(prototypes)
            
            plot_prt_heatmap(mat, word, strategy_name)

            nn_df = get_neighbors(neighbors, word, strategy_name, top_n=10)
            
    summary_df = pd.read_csv(OUT_DIR / "summary_jsd_prt_all_keywords.csv")
    compare_keywords(summary_df, strategy_name, keywords)

if __name__ == "__main__":
    main()