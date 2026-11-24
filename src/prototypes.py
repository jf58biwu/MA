import pickle
import numpy as np
import pandas as pd
from itertools import combinations
import time
from datetime import timedelta
from pathlib import Path

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from collections import defaultdict
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Tuple, Optional

import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity, cosine_distances

from scipy.spatial.distance import pdist
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

from data_import import get_df, load_embeddings
from utils import rebucket, log, make_summary, plot_line, extract_year
from config import OUT_DIR, EMBEDDINGS_DIR
from plotting import _plot_prt_with_null


MIN_OCC_PER_FRAME = 5     # minimum occurrences to compute a reliable prototype
TOP_N_NEIGHBORS   = 20 



def compute_word_prototypes(embeddings, occurrences, word, strategy_name, min_occ=MIN_OCC_PER_FRAME, force=False):
    """
    Mean prototype vector per frame for one word under one strategy.
    Cached on disk; pass force=True to recompute.

    Returns:
        dict { frame -> np.array(768,) }
    """

    vecs   = np.array(embeddings[word])
    frames = rebucket(word, occurrences, strategy_name)

    protos = {}
    for frame in sorted(set(frames)):
        mask = frames == frame
        if mask.sum() >= min_occ:
            protos[frame] = vecs[mask].mean(axis=0)

    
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

        print(f"Computed neighbors for {len(neighbors)} prototypes")
        
        with open(out_path, 'wb') as f:
            pickle.dump(neighbors, f)
    
    return neighbors

def get_neighbors(neighbors, word, strategy_name, top_n, out_dir = None):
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

def make_pivot_neighbors(nn_df, word, strategy_name, out_dir = None):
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

# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════
#  PRT — inverted cosine similarity between prototypes
# ═══════════════════════════════════════════════════════════════

# def prt_consecutive(all_prototypes, keyword, strategy_name):
#     """
#     PRT = 1 / cosine_similarity between each pair of consecutive frame prototypes.
#     Returns: DataFrame with columns ['frame_from', 'frame_to', 'prt']
#     """
#     prototypes = all_prototypes[keyword]
#     frames = sorted(prototypes.keys())
#     rows = []
#     for f1, f2 in zip(frames[:-1], frames[1:]):
#         sim = cosine_similarity(
#             prototypes[f1].reshape(1, -1),
#             prototypes[f2].reshape(1, -1)
#         )[0][0]
#         rows.append({'frame_from': f1, 'frame_to': f2, 'prt': 1 / sim})
    
#     prt_df = pd.DataFrame(rows)
#     out_path = OUT_DIR / f'{keyword}_{strategy_name}_prt.csv'
#     prt_df.to_csv(out_path, index=False)
#     log.info(f"Written to data to {out_path}")
#     return prt_df

# def plot_line(df, keyword, strategy_name, x_label_col, y_col,ylabel, save=True):
#     fig, ax = plt.subplots(figsize=(10, 4))
#     labels = [f"{r[0]}→{r[1]}" for r in zip(df['frame_from'], df['frame_to'])]
#     ax.plot(labels, df[y_col], marker='o', color='#c8763a')
#     ax.set_xticklabels(labels, rotation=45, ha='right')
#     ax.set_ylabel(ylabel)
#     title = f'PRT between consecutive frames — "{keyword}" ({strategy_name})'
#     ax.set_title(title)
#     ax.grid(alpha=0.3)
#     plt.tight_layout()
    
#     out_path = OUT_DIR / f'{keyword}_{strategy_name}_prt.png'
#     if save:
        
#         plt.savefig(out_path, dpi=150, bbox_inches='tight')
#         log.info(f"Saved figure to {out_path}")
#     plt.show()


# def prt_matrix(all_prototypes, word):
#     """
#     Full pairwise PRT matrix across all frames (for heatmap).
#     Returns: DataFrame (frame x frame)
#     """
#     prototypes = all_prototypes[word]
#     frames = sorted(prototypes.keys())
#     mat = pd.DataFrame(np.zeros((len(frames), len(frames))), index=frames, columns=frames)
#     for f1, f2 in combinations(frames, 2):
#         sim = cosine_similarity(
#             prototypes[f1].reshape(1, -1),
#             prototypes[f2].reshape(1, -1)
#         )[0][0]
#         prt = 1 / sim
#         mat.loc[f1, f2] = prt
#         mat.loc[f2, f1] = prt
#     return mat

# def plot_prt_heatmap(mat, word, strategy_name, save=True):
#     fig, ax = plt.subplots(figsize=(max(6, len(mat)*0.8), max(5, len(mat)*0.7)))
#     im = ax.imshow(mat.values, cmap='YlOrRd', vmin=1, vmax=mat.values.max() or 2)
#     ax.set_xticks(range(len(mat.columns))); ax.set_xticklabels(mat.columns, rotation=45, ha='right')
#     ax.set_yticks(range(len(mat.index)));   ax.set_yticklabels(mat.index)
#     for i in range(len(mat.index)):
#         for j in range(len(mat.columns)):
#             ax.text(j, i, f'{mat.values[i,j]:.2f}', ha='center', va='center', fontsize=7,
#                      color='white' if mat.values[i,j] > mat.values.max()*0.5 else 'black')
#     plt.colorbar(im, ax=ax, label='PRT (1 / cosine sim)')
#     ax.set_title(f'PRT heatmap — "{word}" ({strategy_name})')
#     plt.tight_layout()
#     if save:
#         plt.savefig(OUT_DIR / f'{word}_{strategy_name}_prt_heatmap.png', dpi=150, bbox_inches='tight')
#     plt.show()

# def plot_prt_heatmap_multiple_keywords(all_prototypes: dict, words: list = [], strategy_name="5y"):
#     """
#     prt_dfs: dict mapping word -> DataFrame with columns ['frame_from', 'frame_to', 'prt']
#     words: optional subset of words to plot; defaults to all keys
#     """
#     if words is None:
#         words = list(prt_dfs.keys())

#     records = []
#     for word in words:
#         df = prt_consecutive(all_prototypes, word, strategy_name)
#         df['transition'] = df['frame_from'].astype(str) + '→' + df['frame_to'].astype(str)
#         df['word'] = word
#         records.append(df[['word', 'transition', 'prt']])

#     plot_df = (
#         pd.concat(records)
#         .pivot(index='word', columns='transition', values='prt')
#     )

#     fig, ax = plt.subplots(figsize=(len(plot_df.columns) * 0.8 + 2, len(words) * 0.6 + 1))
#     sns.heatmap(
#         plot_df,
#         ax=ax,
#         cmap='YlOrRd',
#         annot=True,
#         fmt='.4f',
#         linewidths=0.5,
#         cbar_kws={'label': 'PRT'}
#     )
#     ax.set_xlabel('Transition')
#     ax.set_ylabel('Word')
#     ax.set_title('PRT across consecutive time frames')
#     plt.xticks(rotation=45, ha='right')
#     plt.tight_layout()
#     plt.show()


# def local_neighborhood_consecutive(all_prototypes, neighbors, keyword, strategy_name, missing_policy="drop", out_dir=None):
#     """
#     Local neighborhood change (Hamilton et al. 2016, eq. 2-3).

#     neighbors: dict { word -> time_bin -> [(neighbor_word, similarity), ...] }
#     all_prototypes: dict { word -> time_bin -> np.array(768,) }

#     missing_policy controls how a neighbor word wj is handled if it lacks a
#     prototype vector at t1 or t2 (e.g. too rare in that decade to get one):
#       - "drop": exclude wj from both s^(t1) and s^(t2) entirely (as if it
#                 were never in the neighbor union). Conservative: only
#                 compares on the shared surviving vocabulary.
#       - "zero": keep wj in the union, and set its similarity entry to 0 for
#                 whichever time bin it's missing in (as if wi has zero
#                 similarity to a word that isn't there). Treats "wj vanished
#                 from the neighborhood" as a strong, informative signal of
#                 change rather than something to average away.

#     Returns: DataFrame with columns
#         ['frame_from', 'frame_to', 'dl', 'n_neighbors_used', 'n_missing']
#     """
#     if missing_policy not in ("drop", "zero"):
#         raise ValueError(f"missing_policy must be 'drop' or 'zero', got {missing_policy!r}")

#     prototypes = all_prototypes[keyword]
#     time_bins = sorted(prototypes.keys())
#     neighbor_bins = neighbors[keyword]

#     rows = []
#     for t1, t2 in zip(time_bins[:-1], time_bins[1:]):
#         if t1 not in neighbor_bins or t2 not in neighbor_bins:
#             log.warning(f"Missing neighbor set for '{keyword}' at {t1} or {t2}, skipping")
#             continue

#         neighbor_words_t1 = {w for w, _ in neighbor_bins[t1]}
#         neighbor_words_t2 = {w for w, _ in neighbor_bins[t2]}
#         union_words = sorted(neighbor_words_t1 | neighbor_words_t2)  # fixed, shared order

#         vec_i_t1 = prototypes[t1].reshape(1, -1)
#         vec_i_t2 = prototypes[t2].reshape(1, -1)

#         s_t1, s_t2 = [], []
#         n_missing = 0
#         for w in union_words:
#             vec_w_t1 = all_prototypes.get(w, {}).get(t1)
#             vec_w_t2 = all_prototypes.get(w, {}).get(t2)

#             if vec_w_t1 is None or vec_w_t2 is None:
#                 n_missing += 1
#                 if missing_policy == "drop":
#                     continue
#                 # missing_policy == "zero"
#                 sim_t1 = 0.0 if vec_w_t1 is None else cosine_similarity(vec_i_t1, vec_w_t1.reshape(1, -1))[0][0]
#                 sim_t2 = 0.0 if vec_w_t2 is None else cosine_similarity(vec_i_t2, vec_w_t2.reshape(1, -1))[0][0]
#                 s_t1.append(sim_t1)
#                 s_t2.append(sim_t2)
#                 continue

#             s_t1.append(cosine_similarity(vec_i_t1, vec_w_t1.reshape(1, -1))[0][0])
#             s_t2.append(cosine_similarity(vec_i_t2, vec_w_t2.reshape(1, -1))[0][0])

#         if len(s_t1) == 0:
#             log.warning(f"No usable neighbor overlap for '{keyword}' between {t1} and {t2}")
#             continue

#         dl = cosine_distances(
#             np.array(s_t1).reshape(1, -1),
#             np.array(s_t2).reshape(1, -1)
#         )[0][0]

#         if missing_policy == "drop":
#             rows.append({
#                 "frame_from": t1,
#                 "frame_to": t2,
#                 "dl_drop": dl,
#                 "n_neighbors_used": len(s_t1),
#                 "n_missing": n_missing,
#             })
#         elif missing_policy == "zero":
#             rows.append({
#                 "frame_from": t1,
#                 "frame_to": t2,
#                 "dl_zero": dl,
#                 "n_neighbors_used": len(s_t1),
#                 "n_missing": n_missing,
#             })

#     dl_df = pd.DataFrame(rows)
#     if out_dir is not None:
#         out_dir = Path(out_dir)
#         out_path = out_dir / f"{keyword}_{strategy_name}_local_neighborhood_{missing_policy}.csv"
#         dl_df.to_csv(out_path, index=False)
#         log.info(f"Written data to {out_path}")
#     return dl_df

# def compare_keywords(summary_df, strategy, keywords, metric):
#     fig, ax = plt.subplots(figsize=(10, 5))
#     subset = summary_df[(summary_df['strategy'] == strategy) & (summary_df['metric'] == metric)]

#     # Establish a single shared, sorted x-axis across all keywords first
#     all_frames = sorted(subset['frame_from'].unique())
#     print(all_frames)
#     x_pos = {frame: i for i, frame in enumerate(all_frames)}

#     for kw in keywords:
#         kw_data = subset[subset['keyword'] == kw].sort_values('frame_from')
#         if kw_data.empty:
#             continue
#         xs = [x_pos[f] for f in kw_data['frame_from']]
#         ax.plot(xs, kw_data['value'], marker='o', label=kw)

#     ax.set_xticks(range(len(all_frames)))
#     ax.set_xticklabels(all_frames, rotation=45, ha='right')
#     ax.set_xlabel('Frame start')
#     if metric == 'prt':
#         ax.set_ylabel(f'Inverted similarity over prototypes (1 / cosine sim)')
#         ax.set_title(f'PRT trajectories — strategy: {strategy}')
#     elif metric == 'jsd':
#         ax.set_ylabel(f'JSD')
#         ax.set_title(f'Jensen-Shannon-Divergence on cluster distribution — strategy: {strategy}')
#     elif metric == 'apd':
#         ax.set_ylabel(f'APD')
#         ax.set_title(f'Average pairwise distance — strategy: {strategy}')
#     ax.legend()
#     ax.grid(alpha=0.3)
#     plt.tight_layout()
#     plt.savefig(OUT_DIR / f'comparison_{metric}_{strategy}.svg', dpi=150, bbox_inches='tight')
#     plt.show()

# # ---------------------------------------------------------------------------
# # Continuous rolling window PRT
# # ---------------------------------------------------------------------------
# """
# Continuous Rolling Window PRT
# ==============================
# Computes PRT between consecutive rolling window prototypes, where the
# window slides year by year over the corpus rather than over pre-defined
# discrete frames.

# For each step position (a year), all token embeddings whose occurrence
# year falls within [year - half_window, year + half_window] are pooled
# into a prototype. PRT is then computed between consecutive step positions.

# This eliminates the need for pre-defined frame boundaries entirely and
# produces a smooth, continuous curve of semantic change over time.

# Data structures:
#     embeddings:  defaultdict(list) keyword -> List[np.ndarray (embed_dim,)]
#     occurrences: defaultdict(list) keyword ->
#                  List[(passage_id, token_id, doc_id, date_string)]
#     Parallel: embeddings[keyword][i] <-> occurrences[keyword][i]

# Dependencies:
#     pip install numpy pandas matplotlib scikit-learn
# """

# def prt_rolling_continuous(
#     embeddings: defaultdict,
#     occurrences: defaultdict,
#     keyword: str,
#     out_dir: Path,
#     window_years: int = 20,
#     step_years: int = 5,
#     min_tokens: int = 10,
#     bootstrap: bool = False,
#     n_iter: int = 1000,
#     ci: float = 95.0,
#     corpus_start: int | None = None,
#     corpus_end: int | None = None,
# ) -> pd.DataFrame:
#     """
#     Compute PRT between consecutive year-based rolling window prototypes.

#     For each step position, pools all token embeddings within a window
#     of window_years centered on that year. Slides forward by step_years
#     at each step. PRT is computed between consecutive window prototypes.

#     Window positions are determined automatically from the actual year
#     range of the corpus — no frame boundaries need to be specified.

#     Args:
#         embeddings:     defaultdict(list) keyword -> List[np.ndarray]
#         occurrences:    defaultdict(list) keyword ->
#                         List[(passage_id, token_id, doc_id, date_string)]
#         keyword:        Target word.
#         out_dir:        Output directory for CSV and plots.
#         window_years:   Total width of rolling window in years.
#                         Each window covers [center - window_years//2,
#                         center + window_years//2].
#         step_years:     Number of years to advance between windows.
#                         Smaller step = smoother curve, more computation.
#         min_tokens:     Minimum number of token embeddings required for
#                         a window position to be included. Positions with
#                         fewer tokens are skipped — avoids unreliable
#                         prototypes from very sparse periods.
#         bootstrap:      If True, compute bootstrap confidence intervals.
#         n_iter:         Bootstrap iterations.
#         ci:             Confidence interval width in percent.

#     Returns:
#         DataFrame with one row per consecutive window pair, columns:
#             center_from, center_to,
#             prt or (mean_prt, ci_low, ci_high),
#             n_tokens_from, n_tokens_to,
#             and optionally n_samples (if bootstrap=True)
#     """
#     emb_list = embeddings[keyword]
#     occ_list = occurrences[keyword]

#     if len(emb_list) != len(occ_list):
#         raise ValueError(
#             f"embeddings and occurrences not parallel for '{keyword}': "
#             f"{len(emb_list)} vs {len(occ_list)}"
#         )

#     if len(emb_list) == 0:
#         raise ValueError(f"No embeddings found for '{keyword}'.")

#     # Extract year for every token occurrence once
#     years = np.array([extract_year(occ[3]) for occ in occ_list])
#     emb_array = np.stack(emb_list)  # shape: (n_total_tokens, embed_dim)
#     if corpus_start is None:
#         corpus_start = int(years.min())
#     if corpus_end is None:
#         corpus_end   = int(years.max())
    
#     half_window  = window_years // 2

#     print(f"\nKeyword: '{keyword}'")
#     print(f"Corpus year range: {corpus_start}–{corpus_end}")
#     print(f"Window: {window_years} years | Step: {step_years} years")
#     print(f"Total tokens: {len(emb_list)}")

#     # Generate window center positions covering the corpus year range
#     # Start and end are inset by half_window so each window is fully
#     # within the corpus range
#     centers = list(range(
#         corpus_start + half_window,
#         corpus_end   - half_window + 1,
#         step_years,
#     ))

#     if len(centers) < 2:
#         raise ValueError(
#             f"Too few window positions ({len(centers)}) for '{keyword}'. "
#             f"Reduce window_years or step_years."
#         )

#     # Collect pooled embeddings for each center position
#     windows = []
#     all_windows = []
#     for center in centers:
#         lo_year = center - half_window
#         hi_year = center + half_window
#         mask = (years >= lo_year) & (years <= hi_year)
#         pooled = emb_array[mask]
#         all_windows.append((center, pooled))

#         if len(pooled) < min_tokens:
#             print(f"  Skipping center={center} "
#                   f"({len(pooled)} tokens < min_tokens={min_tokens})")
#             continue

#         windows.append((center, pooled))

#     print(f"Valid window positions: {len(windows)} "
#           f"(skipped {len(centers) - len(windows)} below min_tokens)")

#     if len(windows) < 2:
#         raise ValueError(
#             f"Need at least 2 valid windows for '{keyword}'. "
#             f"Lower min_tokens or increase window_years."
#         )

#     window_counts = pd.DataFrame([
#     {"center": center, "n_tokens": len(pooled)}
#     for center, pooled in all_windows   # all windows, before filtering
#     ])

#     # Bootstrap subsample size fixed to smallest window
#     lo_ci = (100 - ci) / 2
#     hi_ci = 100 - lo_ci

#     if bootstrap:
#         n = min(len(pooled) for _, pooled in windows)
#         print(f"Bootstrap subsample size n={n} (smallest window)")

#     # Compute PRT between consecutive windows
#     rows = []
#     for (center1, pooled1), (center2, pooled2) in zip(windows[:-1], windows[1:]):

#         if not bootstrap:
#             proto1 = pooled1.mean(axis=0)
#             proto2 = pooled2.mean(axis=0)
#             sim = cosine_similarity(
#                 proto1.reshape(1, -1),
#                 proto2.reshape(1, -1)
#             )[0][0]
#             rows.append({
#                 "center_from":   center1,
#                 "center_to":     center2,
#                 "prt":           float(1 / sim),
#                 "n_tokens_from": len(pooled1),
#                 "n_tokens_to":   len(pooled2),
#             })

#         else:
#             prt_values = np.empty(n_iter)
#             for i in range(n_iter):
#                 idx1 = np.random.choice(len(pooled1), size=n, replace=True)
#                 idx2 = np.random.choice(len(pooled2), size=n, replace=True)
#                 proto1 = pooled1[idx1].mean(axis=0)
#                 proto2 = pooled2[idx2].mean(axis=0)
#                 sim = cosine_similarity(
#                     proto1.reshape(1, -1),
#                     proto2.reshape(1, -1)
#                 )[0][0]
#                 prt_values[i] = 1 / sim

#             rows.append({
#                 "center_from":   center1,
#                 "center_to":     center2,
#                 "mean_prt":      float(np.mean(prt_values)),
#                 "ci_low":        float(np.percentile(prt_values, lo_ci)),
#                 "ci_high":       float(np.percentile(prt_values, hi_ci)),
#                 "n_tokens_from": len(pooled1),
#                 "n_tokens_to":   len(pooled2),
#                 "n_samples":     n,
#             })

#     prt_df = pd.DataFrame(rows)

#     # Save CSV
#     out_dir = Path(out_dir)
#     out_dir.mkdir(parents=True, exist_ok=True)
#     suffix = "bootstrap" if bootstrap else "simple"
#     csv_path = (out_dir /
#                 f"{keyword}_prt_continuous"
#                 f"_w{window_years}_s{step_years}_{suffix}.csv")
#     prt_df.to_csv(csv_path, index=False)
#     print(f"Saved CSV: {csv_path}")

#     # Plot
#     plot_prt_continuous(
#         prt_df=prt_df,
#         window_counts=window_counts,
#         keyword=keyword,
#         out_dir=out_dir,
#         window_years=window_years,
#         step_years=step_years,
#         min_tokens=min_tokens,
#         bootstrap=bootstrap,
#     )

#     return prt_df


# # ---------------------------------------------------------------------------
# # Plot
# # ---------------------------------------------------------------------------

# def plot_prt_continuous(
#     prt_df: pd.DataFrame,
#     window_counts: pd.DataFrame,
#     keyword: str,
#     out_dir: Path,
#     window_years: int,
#     step_years: int,
#     min_tokens: int,
#     bootstrap: bool = False,
#     figsize: Tuple[int, int] = (12, 4),

#     color: str = "#2c7bb6",
# ) -> None:
#     """
#     Plot continuous rolling window PRT as a curve over time.

#     X axis is the midpoint between consecutive window centers,
#     giving an intuitive sense of when the change is occurring.
#     """
#     out_dir = Path(out_dir)

#     # X position: midpoint between the two window centers
    
#     prt_col = "mean_prt" if bootstrap else "prt"
#     x_prt    = (prt_df["center_from"] + prt_df["center_to"]) / 2
#     x_tokens = window_counts["center"]

#     fig, (ax, ax_n) = plt.subplots(
#     2, 1, figsize=(12, 6),
#     gridspec_kw={"height_ratios": [3, 1]},
#     sharex=True,
#     )
#     # plot PRT on ax_prt as normal
#     # plot n_tokens on ax_n as bars
#     ax_n.bar(x_tokens, window_counts["n_tokens"],
#              width=step_years * 0.8,    # bar width proportional to step
#              color="#3a3a5a", alpha=0.7)
#     ax_n.axhline(y=min_tokens, color="#c8553d", linewidth=0.8,
#                  linestyle="--", label=f"min_tokens={min_tokens}")
#     ax_n.set_ylabel("Tokens", fontsize=9)
    
#     if bootstrap:
#         ax.fill_between(
#             x_prt,
#             prt_df["ci_low"],
#             prt_df["ci_high"],
#             alpha=0.2,
#             color=color,
#             label=f"95% CI (bootstrap, n={prt_df['n_samples'].iloc[0]})",
#         )
#         ax.plot(
#             x_prt, prt_df[prt_col],
#             "o-", color=color,
#             linewidth=1.5, markersize=4,
#             label="Mean PRT",
#         )
#     else:
#         ax.plot(
#             x_prt, prt_df[prt_col],
#             "o-", color=color,
#             linewidth=1.5, markersize=4,
#             label="PRT",
#         )

#     ax.set_xlabel("Year (midpoint between window centers)", fontsize=10)
#     ax.set_ylabel("PRT (1 / cosine similarity)", fontsize=10)
#     ax.set_title(
#         f"Continuous Rolling Window PRT — '{keyword}'"
#         f" (window={window_years}yr, step={step_years}yr)",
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
#                 f"{keyword}_prt_continuous"
#                 f"_w{window_years}_s{step_years}_{suffix}.{ext}")
#         fig.savefig(path, dpi=150, bbox_inches="tight")
#         print(f"Saved plot: {path}")

#     plt.show()


#
# PRT (as of 26/10/2026)
#

# from collections import defaultdict
# from pathlib import Path
# from typing import Tuple

# import matplotlib.pyplot as plt
# import matplotlib.ticker as ticker
# import numpy as np
# import pandas as pd

# # Assumes extract_year() is defined elsewhere, as before.


# def _cosine_rows(m1: np.ndarray, m2: np.ndarray) -> np.ndarray:
#     """
#     Row-wise cosine similarity between two arrays of prototype vectors.

#     Args:
#         m1, m2: arrays of shape (k, dim), or (dim,) for a single pair.
#     Returns:
#         Array of shape (k,) with one cosine similarity per row pair.
#     """
#     m1 = np.atleast_2d(m1)
#     m2 = np.atleast_2d(m2)
#     dot   = np.sum(m1 * m2, axis=1)
#     norms = np.linalg.norm(m1, axis=1) * np.linalg.norm(m2, axis=1)
#     return dot / norms


# def _plot_prt_with_null(
#     df: pd.DataFrame,
#     side_counts: pd.DataFrame,
#     keyword: str,
#     out_dir: Path,
#     half_window_years: int,
#     step_years: int,
#     min_tokens: int,
#     ci: float,
#     tokens_view: str = "effective",   # "effective" | "sides" | "both"
#     log_tokens: bool = False,
#     figsize: Tuple[int, int] = (12, 6),
#     color: str = "#2c7bb6",
#     null_color: str = "#888888",
#     before_color: str = "#7b3294",
#     after_color: str = "#1b9e77",
#     eff_color: str = "#3a3a5a",
#     skip_color: str = "#c8553d",
# ) -> None:
#     """
#     Two-panel plot sharing the boundary-year x axis.

#     Top:    observed PRT vs. permutation null band.
#     Bottom: sample size behind each point. By default this is the effective
#             sample size n_eff = 1 / (1/n_before + 1/n_after) = n1*n2/(n1+n2).

#     Why n_eff: the noise in a difference between two means scales with
#     sqrt(1/n1 + 1/n2) = 1/sqrt(n_eff), so n_eff tracks the noise floor of
#     the comparison. It is dominated by the smaller side, and always lies
#     between min(n1, n2)/2 (equal sides) and min(n1, n2) (one side huge).

#     Boundary years skipped for having too few tokens on either side are
#     shaded in both panels.
#     """
#     if tokens_view not in ("effective", "sides", "both"):
#         raise ValueError("tokens_view must be 'effective', 'sides' or 'both'.")

#     out_dir = Path(out_dir)
#     w = half_window_years
#     x = df["year"]

#     fig, (ax, ax_n) = plt.subplots(
#         2, 1, figsize=figsize,
#         gridspec_kw={"height_ratios": [3, 1.3]},
#         sharex=True,
#     )

#     # ---- Top panel: PRT with null band ---------------------------------
#     ax.fill_between(x, df["null_low"], df["null_high"],
#                     alpha=0.2, color=color,
#                     label=f"Null band ({ci:.0f}%)")
#     ax.plot(x, df["null_mean"], "--", color=null_color,
#             linewidth=1.0, label="Null mean")
#     ax.plot(x, df["prt"], "o-", color=color,
#             linewidth=1.5, markersize=4, label="PRT")

#     ax.set_ylabel("PRT (1 / cosine similarity)", fontsize=10)
#     ax.set_title(
#         f"PRT vs. permutation null — '{keyword}' "
#         f"(±{w}yr around t, step={step_years}yr)",
#         fontsize=10, pad=12,
#     )
#     ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
#     ax.grid(axis="y", linestyle="--", alpha=0.4)
#     ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)

#     # ---- Bottom panel: sample size behind each point -------------------
#     sc = side_counts.sort_values("year").copy()

#     # Effective sample size; the np.where guards against 0/0 in years
#     # where both sides are empty.
#     denom = sc["n_before"] + sc["n_after"]
#     sc["n_eff"] = np.where(denom > 0,
#                            sc["n_before"] * sc["n_after"] / denom,
#                            0.0)

#     if tokens_view in ("sides", "both"):
#         # In "both" mode the side lines are thinner and fainter so the
#         # effective n stays the main signal.
#         lw    = 1.5 if tokens_view == "sides" else 0.8
#         alpha = 1.0 if tokens_view == "sides" else 0.6
#         ax_n.plot(sc["year"], sc["n_before"], "-", color=before_color,
#                   linewidth=lw, alpha=alpha, label=f"Before: [t−{w}, t)")
#         ax_n.plot(sc["year"], sc["n_after"], "-", color=after_color,
#                   linewidth=lw, alpha=alpha, label=f"After: [t, t+{w})")
#         # min_tokens is a per-side rule, so it only makes sense next to
#         # the per-side lines (not next to n_eff alone).
#         ax_n.axhline(y=min_tokens, color=skip_color, linewidth=0.8,
#                      linestyle="--", label=f"min_tokens={min_tokens} per side")

#     if tokens_view in ("effective", "both"):
#         ax_n.fill_between(sc["year"], sc["n_eff"], alpha=0.12, color=eff_color)
#         ax_n.plot(sc["year"], sc["n_eff"], "-", color=eff_color,
#                   linewidth=1.5, label="Effective n = n₁n₂ / (n₁+n₂)")

#     # Shade boundary years that were skipped (either side below
#     # min_tokens), in both panels, so gaps in the PRT curve have a cause.
#     skipped = sc[(sc["n_before"] < min_tokens) | (sc["n_after"] < min_tokens)]
#     for i, t in enumerate(skipped["year"]):
#         for a in (ax, ax_n):
#             a.axvspan(t - step_years / 2, t + step_years / 2,
#                       color=skip_color, alpha=0.12, linewidth=0,
#                       label="Skipped (too few tokens)"
#                       if (i == 0 and a is ax_n) else None)

#     if log_tokens:
#         ax_n.set_yscale("log")
#     else:
#         ax_n.set_ylim(bottom=0)

#     ax_n.set_xlabel("Boundary year t", fontsize=10)
#     ax_n.set_ylabel("Effective n" if tokens_view == "effective"
#                     else "Tokens", fontsize=9)
#     ax_n.grid(axis="y", linestyle="--", alpha=0.4)

#     ax.legend(fontsize=8)
#     ax_n.legend(fontsize=8, loc="upper left",
#                 ncol=2 if tokens_view != "effective" else 1)
#     plt.tight_layout()

#     for ext in ("png", "svg"):
#         path = (out_dir /
#                 f"{keyword}_prt_permutation"
#                 f"_h{w}_s{step_years}.{ext}")
#         fig.savefig(path, dpi=150, bbox_inches="tight")
#         print(f"Saved plot: {path}")
#     plt.show()


# def prt_boundary_permutation(
#     embeddings: defaultdict,
#     occurrences: defaultdict,
#     keyword: str,
#     out_dir: Path,
#     half_window_years: int = 10,
#     step_years: int = 1,
#     min_tokens: int = 10,
#     n_perm: int = 1000,
#     ci: float = 95.0,
#     corpus_start: int | None = None,
#     corpus_end: int | None = None,
#     perm_chunk: int = 200,
#     seed: int | None = None,
#     plot: bool = True,
# ) -> pd.DataFrame:
#     """
#     For each boundary year t, compare the prototype (mean token embedding) of
#     tokens in [t - half_window_years, t) with that of tokens in
#     [t, t + half_window_years), and test the observed PRT against a
#     permutation null.

#     PRT = 1 / cosine_similarity(prototype_before, prototype_after).

#     Why a permutation test instead of a bootstrap:
#       The bootstrap measures how precisely PRT is estimated. The permutation
#       test asks a different question: "if the window a token came from made no
#       difference, how large a PRT would we see anyway?" Even with no real
#       change, two finite samples give slightly different prototypes, so PRT is
#       always a bit above 1. The null distribution tells us how much.

#     Procedure for each boundary year t:
#       1. Observed PRT from the real before/after split.
#       2. Pool the tokens of this pair only, shuffle them, split them back into
#          groups of the original sizes (n_before, n_after), compute the PRT
#          between the two shuffled groups. Repeat n_perm times.
#       3. Summarise the null (mean, central band) and compute a one-sided
#          p-value: the share of null PRTs at least as large as the observed one.

#     The two windows are half-open and never share a token, so the test is
#     valid for every year. Neighbouring years share most of their data, so each
#     year's test is valid on its own, but the curve is not 100 independent tests.

#     Args:
#         embeddings:        defaultdict(list) keyword -> List[np.ndarray]
#         occurrences:       defaultdict(list) keyword ->
#                            List[(passage_id, token_id, doc_id, date_string)]
#         keyword:           Target word.
#         out_dir:           Output directory for CSV and plots.
#         half_window_years: Width of EACH side of the boundary. Each point uses
#                            2 * half_window_years of data in total.
#         step_years:        Step of the boundary year t (1 = one point per year).
#         min_tokens:        Minimum tokens required on EACH side of the boundary.
#         n_perm:            Number of permutations per boundary year.
#         ci:                Width (in percent) of the central null band.
#         corpus_start/end:  Optional year range; defaults to the data range.
#         perm_chunk:        Permutations processed at once (memory/speed trade-
#                            off; the working matrix is perm_chunk x n_tokens).
#         seed:              Random seed for reproducibility.

#     Returns:
#         DataFrame with columns:
#             year             boundary year t (x axis),
#             prt              observed PRT,
#             null_mean        mean PRT under the null (noise baseline),
#             null_low/high    edges of the central null band,
#             prt_excess       prt - null_mean,
#             p_value          one-sided permutation p-value,
#             n_tokens_from/to tokens before / after the boundary.
#     """
#     emb_list = embeddings[keyword]
#     occ_list = occurrences[keyword]

#     if len(emb_list) != len(occ_list):
#         raise ValueError(
#             f"embeddings and occurrences not parallel for '{keyword}': "
#             f"{len(emb_list)} vs {len(occ_list)}"
#         )
#     if len(emb_list) == 0:
#         raise ValueError(f"No embeddings found for '{keyword}'.")

#     # Random number generator; a seed makes the whole run reproducible.
#     rng = np.random.default_rng(seed)
#     w = half_window_years

#     # Year of every token, and the embedding matrix (n_tokens, dim).
#     years     = np.array([extract_year(occ[3]) for occ in occ_list])
#     emb_array = np.stack(emb_list)

#     if corpus_start is None:
#         corpus_start = int(years.min())
#     if corpus_end is None:
#         corpus_end = int(years.max())

#     print(f"\nPRT permutation | Keyword: '{keyword}'")
#     print(f"Corpus year range: {corpus_start}–{corpus_end}")
#     print(f"Half-window: {w}yr | Step: {step_years}yr | Permutations: {n_perm}")
#     print(f"Total tokens: {len(emb_list)}")

#     lo_ci = (100 - ci) / 2
#     hi_ci = 100 - lo_ci

#     # Boundary years: both full windows must fit inside the corpus range.
#     # The "before" window starts at t - w (>= corpus_start) and the "after"
#     # window covers up to year t + w - 1 (<= corpus_end).
#     boundaries = range(corpus_start + w, corpus_end - w + 2, step_years)

#     rows = []
#     skipped = 0
#     min_sim_seen = np.inf  # sanity check: PRT = 1/sim needs sim well above 0

    
#     side_counts = []  # token counts for EVERY boundary year, incl. skipped ones

#     for t in boundaries:
#         # Half-open intervals: year t belongs ONLY to the "after" window, so
#         # no token can ever be in both groups.
#         emb_before = emb_array[(years >= t - w) & (years < t)]
#         emb_after  = emb_array[(years >= t)     & (years < t + w)]
#         n1, n2 = len(emb_before), len(emb_after)
#         side_counts.append({"year": t, "n_before": n1, "n_after": n2})
#         # Skip boundaries where either side is too sparse to be meaningful.
#         if n1 < min_tokens or n2 < min_tokens:
#             skipped += 1
#             continue

#         # Work in float64: PRT values sit very close to 1, so float32
#         # rounding could blur small differences.
#         emb_before = emb_before.astype(np.float64)
#         emb_after  = emb_after.astype(np.float64)

#         # --------------------------------------------------------------
#         # 1) Observed PRT from the real split
#         # --------------------------------------------------------------
#         sim_obs = _cosine_rows(emb_before.mean(axis=0),
#                                emb_after.mean(axis=0))[0]
#         prt_obs = 1.0 / sim_obs

#         # --------------------------------------------------------------
#         # 2) Null distribution via permutation (this pair only)
#         # --------------------------------------------------------------
#         # Pool the tokens of THIS pair. Shuffling across the whole series
#         # would mix in unrelated periods and the null would no longer match
#         # the question being asked.
#         pooled = np.concatenate([emb_before, emb_after])  # (N, dim)
#         N      = n1 + n2
#         total  = pooled.sum(axis=0)                       # sum of all vectors

#         sim_null = np.empty(n_perm)
#         done = 0
#         while done < n_perm:
#             b = min(perm_chunk, n_perm - done)

#             # For each of b permutations, pick a random group of n1 tokens
#             # to play the role of "before": argsort of random numbers gives
#             # a random ordering, and we keep the first n1 positions.
#             chosen = np.argsort(rng.random((b, N)), axis=1)[:, :n1]

#             # Membership matrix: member[k, j] = 1 if token j is in the fake
#             # "before" group of permutation k, else 0.
#             member = np.zeros((b, N))
#             np.put_along_axis(member, chosen, 1.0, axis=1)

#             # One matrix product gives the SUM of the chosen vectors for all
#             # b permutations at once. The "after" sum is the total minus it,
#             # so we never have to build the complement group explicitly.
#             sums1 = member @ pooled          # (b, dim)
#             proto1 = sums1 / n1              # fake "before" prototypes
#             proto2 = (total - sums1) / n2    # fake "after" prototypes

#             sim_null[done:done + b] = _cosine_rows(proto1, proto2)
#             done += b

#         # PRT is a monotone transform of the cosine, so the rank-based
#         # p-value below is the same as testing the similarity directly.
#         prt_null = 1.0 / sim_null
#         min_sim_seen = min(min_sim_seen, sim_obs, sim_null.min())

#         # --------------------------------------------------------------
#         # 3) Summaries of the null
#         # --------------------------------------------------------------
#         null_mean = float(np.mean(prt_null))

#         # One-sided p-value: share of null PRTs at least as large as the
#         # observed one (only a LARGE shift counts as evidence of change).
#         # The +1 counts the observed value as one possible permutation, so
#         # p is never exactly 0.
#         p_value = (1 + np.sum(prt_null >= prt_obs)) / (n_perm + 1)

#         rows.append({
#             "year":          t,  # boundary year, used as the x axis
#             "prt":           float(prt_obs),
#             "null_mean":     null_mean,
#             "null_low":      float(np.percentile(prt_null, lo_ci)),
#             "null_high":     float(np.percentile(prt_null, hi_ci)),
#             "prt_excess":    float(prt_obs - null_mean),
#             "p_value":       float(p_value),
#             "n_tokens_from": n1,
#             "n_tokens_to":   n2,
#         })

#     print(f"Valid boundary years: {len(rows)} "
#           f"(skipped {skipped} below min_tokens={min_tokens} per side)")

#     if len(rows) == 0:
#         raise ValueError(
#             f"No valid boundary years for '{keyword}'. "
#             f"Lower min_tokens or half_window_years."
#         )

#     # Sanity check for PRT = 1/sim: it is only well-behaved while the
#     # similarity is clearly positive.
#     print(f"Minimum cosine similarity seen (observed + null): {min_sim_seen:.4f}")
#     if min_sim_seen < 0.1:
#         print("WARNING: similarity close to 0; PRT = 1/sim is unstable. "
#               "Consider testing 1 - sim instead.")

#     prt_df = pd.DataFrame(rows)

#     prt_df["half_window_years"] = half_window_years
#     prt_df["step_years"]        = step_years
#     prt_df["min_tokens"]        = min_tokens
#     prt_df["ci"]                = ci
#     prt_df["n_perm"]            = n_perm

#     prt_df["mean_prt"] = prt_df["prt"].mean()

#     # ------------------------------------------------------------------
#     # Save results
#     # ------------------------------------------------------------------
#     out_dir = Path(out_dir)
#     out_dir.mkdir(parents=True, exist_ok=True)
#     csv_path = (out_dir /
#                 f"{keyword}_prt_boundary"
#                 f"_h{half_window_years}_s{step_years}_permutation.csv")
#     prt_df.to_csv(csv_path, index=False)
#     print(f"Saved CSV: {csv_path}")

#     # PLot
#     if plot:
#         _plot_prt_with_null(
#             df=prt_df,
#             side_counts=pd.DataFrame(side_counts),
#             keyword=keyword,
#             out_dir=out_dir,
            
#             tokens_view='both',
#             half_window_years=half_window_years,
#             step_years=step_years,
#             min_tokens=min_tokens,
#             ci=ci,
#         )

#     return prt_df


#
# Target word - keyword similarity as of 26/10/2026
#

# from collections import defaultdict
# from pathlib import Path
# from typing import Dict, List, Tuple

# import matplotlib.pyplot as plt
# import matplotlib.ticker as ticker
# import numpy as np
# import pandas as pd
# import scipy.sparse as sp

# # Assumes extract_year() and _cosine_rows() are defined, as in the PRT code.


# def _window_prototypes(
#     emb: np.ndarray,
#     year_idx: np.ndarray,
#     n_years: int,
#     lo_idx: np.ndarray,
#     hi_idx: np.ndarray,
#     window_counts: np.ndarray,
# ) -> np.ndarray:
#     """
#     Prototype (mean embedding) of every window at once.

#     Args:
#         emb:           (n_tokens, dim) token embeddings.
#         year_idx:      (n_tokens,) year index (0..n_years-1) of each token.
#                        For the null, this array is a shuffled copy.
#         n_years:       Length of the year grid.
#         lo_idx/hi_idx: (n_windows,) first/last year index of each window.
#         window_counts: (n_windows,) number of tokens per window
#                        (identical for observed and shuffled data).
#     Returns:
#         (n_windows, dim) array of prototypes.
#     """
#     n_tokens = len(year_idx)

#     # Sparse one-hot matrix (n_years x n_tokens): multiplying it with the
#     # embeddings sums the embeddings of all tokens that carry the same year.
#     A = sp.csr_matrix(
#         (np.ones(n_tokens), (year_idx, np.arange(n_tokens))),
#         shape=(n_years, n_tokens),
#     )
#     per_year = A @ emb                       # (n_years, dim) sum per year

#     # Cumulative sums turn "sum over a window of years" into one subtraction,
#     # so no loop over windows is needed.
#     csum = np.vstack([np.zeros((1, emb.shape[1])),
#                       np.cumsum(per_year, axis=0)])
#     sums = csum[hi_idx + 1] - csum[lo_idx]
#     return sums / window_counts[:, None]


# def keyword_similarity_permutation(
#     embeddings: defaultdict,
#     occurrences: defaultdict,
#     target_word: str,
#     keyword: str,
#     window_years: int = 10,
#     step_years: int = 1,
#     min_tokens: int = 10,
#     n_perm: int = 1000,
#     ci: float = 95.0,
#     seed: int | None = None,
# ) -> pd.DataFrame:
#     """
#     Cosine similarity between target_word and keyword prototypes in each
#     rolling window, with a permutation baseline computed ACROSS time.

#     Observed: for each window, prototype(target) vs prototype(keyword), plus
#     the number of tokens of each word in the window.

#     Baseline: for each word SEPARATELY, the year labels are randomly
#     reassigned among that word's own tokens, over the whole corpus. Each word
#     keeps exactly its observed token count per year, but the link between a
#     token's embedding and its year is removed. The rolling similarity is then
#     recomputed on the same windows. Repeating this n_perm times gives, for
#     every window, the null mean and a central band.

#     The baseline is therefore sensitive to token counts (sparse windows give
#     noisier prototypes and a lower, wider null) but its LEVEL reflects the
#     corpus-wide relationship of the two words, not the specific time frame.

#     Windows follow your original definition: centred on `center`, covering
#     [center - window_years//2, center + window_years//2] (both ends
#     included), on the union year range of the two words. Only windows where
#     BOTH words have at least min_tokens are kept; the same windows are used
#     for the null.

#     Returns:
#         DataFrame with columns: center, similarity, null_mean, null_low,
#         null_high, n_tokens_target, n_tokens_keyword.
#     """
#     if target_word not in embeddings or keyword not in embeddings:
#         missing = [w for w in [target_word, keyword] if w not in embeddings]
#         raise ValueError(f"Missing embeddings for: {missing}")

#     rng = np.random.default_rng(seed)

#     years_t = np.array([extract_year(o[3]) for o in occurrences[target_word]])
#     years_k = np.array([extract_year(o[3]) for o in occurrences[keyword]])

#     # float64: similarities sit close to 1, so keep precision in the sums.
#     emb_t = np.stack(embeddings[target_word]).astype(np.float64)
#     emb_k = np.stack(embeddings[keyword]).astype(np.float64)

#     all_years    = np.concatenate([years_t, years_k])
#     corpus_start = int(all_years.min())
#     corpus_end   = int(all_years.max())
#     n_years      = corpus_end - corpus_start + 1
#     half         = window_years // 2

#     yidx_t = years_t - corpus_start
#     yidx_k = years_k - corpus_start

#     # Window centres, and the first/last year index each window covers.
#     centers = np.arange(corpus_start + half, corpus_end - half + 1, step_years)
#     lo_idx  = centers - half - corpus_start
#     hi_idx  = centers + half - corpus_start

#     # Token counts per window (cumulative sum over the per-year counts).
#     def window_counts(yidx):
#         per_year = np.bincount(yidx, minlength=n_years)
#         csum = np.concatenate([[0], np.cumsum(per_year)])
#         return csum[hi_idx + 1] - csum[lo_idx]

#     n_t = window_counts(yidx_t)
#     n_k = window_counts(yidx_k)

#     # Keep only windows where both words have enough tokens.
#     valid = (n_t >= min_tokens) & (n_k >= min_tokens)
#     if not valid.any():
#         raise ValueError(
#             f"No valid windows for '{target_word}' vs '{keyword}'. "
#             f"Lower min_tokens or increase window_years."
#         )
#     centers, lo_idx, hi_idx = centers[valid], lo_idx[valid], hi_idx[valid]
#     n_t, n_k = n_t[valid].astype(float), n_k[valid].astype(float)

#     # ---- Observed similarity -------------------------------------------
#     proto_t = _window_prototypes(emb_t, yidx_t, n_years, lo_idx, hi_idx, n_t)
#     proto_k = _window_prototypes(emb_k, yidx_k, n_years, lo_idx, hi_idx, n_k)
#     sim_obs = _cosine_rows(proto_t, proto_k)

#     # ---- Null: shuffle year labels within each word --------------------
#     # One permutation reassigns every token of a word to a new year, then
#     # recomputes the WHOLE similarity curve, so each permutation yields one
#     # complete null curve.
#     sim_null = np.empty((n_perm, len(centers)))
#     for i in range(n_perm):
#         p_t = _window_prototypes(emb_t, rng.permutation(yidx_t),
#                                  n_years, lo_idx, hi_idx, n_t)
#         p_k = _window_prototypes(emb_k, rng.permutation(yidx_k),
#                                  n_years, lo_idx, hi_idx, n_k)
#         sim_null[i] = _cosine_rows(p_t, p_k)

#     lo_ci = (100 - ci) / 2
#     hi_ci = 100 - lo_ci

#     sim_df = pd.DataFrame({
#         "center":           centers,
#         "similarity":       sim_obs,
#         "null_mean":        sim_null.mean(axis=0),
#         "null_low":         np.percentile(sim_null, lo_ci, axis=0),
#         "null_high":        np.percentile(sim_null, hi_ci, axis=0),
#         "n_tokens_target":  n_t.astype(int),
#         "n_tokens_keyword": n_k.astype(int),
#     })

#     sim_df["window_years"] =    window_years
#     sim_df["step_years"]        = step_years
#     sim_df["min_tokens"]        = min_tokens
#     sim_df["ci"]                = ci
#     sim_df["n_perm"]            = n_perm

#     return sim_df


# def plot_similarity_with_null(
#     df: pd.DataFrame,
#     target_word: str,
#     keyword: str,
#     out_dir: Path,
#     window_years: int,
#     step_years: int,
#     min_tokens: int,
#     ci: float,
#     figsize: Tuple[int, int] = (12, 6),
#     color: str = "#2c7bb6",
#     null_color: str = "#888888",
#     target_color: str = "#7b3294",
#     keyword_color: str = "#1b9e77",
#     skip_color: str = "#c8553d",
# ) -> None:
#     """
#     Two panels sharing the window-centre axis:
#       top:    similarity vs. permutation baseline (null mean and band)
#       bottom: tokens of each word in the window, with min_tokens
#     """
#     out_dir = Path(out_dir)
#     out_dir.mkdir(parents=True, exist_ok=True)

#     # Put skipped windows back as NaN rows so lines and bands break at gaps.
#     grid = np.arange(int(df["center"].min()), int(df["center"].max()) + 1,
#                      step_years)
#     d = (df.set_index("center")
#            .reindex(pd.Index(grid, name="center"))
#            .reset_index())
#     x = d["center"]

#     fig, (ax, ax_n) = plt.subplots(
#         2, 1, figsize=figsize,
#         gridspec_kw={"height_ratios": [3, 1.3]},
#         sharex=True,
#     )

#     ax.fill_between(x, d["null_low"], d["null_high"], alpha=0.2,
#                     color=null_color, label=f"Null band ({ci:.0f}%)")
#     ax.plot(x, d["null_mean"], "--", color=null_color, linewidth=1.0,
#             label="Null mean")
#     ax.plot(x, d["similarity"], "o-", color=color, linewidth=1.5,
#             markersize=4, label="Similarity")
#     ax.set_ylabel("Cosine similarity", fontsize=10)
#     ax.set_title(
#         f"'{target_word}' vs '{keyword}' — similarity vs. permutation "
#         f"baseline (window={window_years}yr, step={step_years}yr)",
#         fontsize=10, pad=12,
#     )
#     ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
#     ax.grid(axis="y", linestyle="--", alpha=0.4)
#     ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)
#     ax.legend(fontsize=8)

#     ax_n.plot(x, d["n_tokens_target"], "-", color=target_color,
#               linewidth=1.5, label=target_word)
#     ax_n.plot(x, d["n_tokens_keyword"], "-", color=keyword_color,
#               linewidth=1.5, label=keyword)
#     ax_n.axhline(min_tokens, color=skip_color, linewidth=0.8, linestyle="--",
#                  label=f"min_tokens={min_tokens}")
#     ax_n.set_ylabel("Tokens in window", fontsize=9)
#     ax_n.set_xlabel("Window centre (year)", fontsize=10)
#     ax_n.grid(axis="y", linestyle="--", alpha=0.4)
#     ax_n.legend(fontsize=8)

#     plt.tight_layout()

#     stem = (f"sim_{target_word}_vs_{keyword}"
#             f"_w{window_years}_s{step_years}_permutation")
#     for ext in ("png", "svg"):
#         path = out_dir / f"{stem}.{ext}"
#         fig.savefig(path, dpi=150, bbox_inches="tight")
#         print(f"  Saved plot: {path}")
#     plt.show()


# def compute_all_similarities_permutation(
#     embeddings: defaultdict,
#     occurrences: defaultdict,
#     target_word: str,
#     keywords: List[str],
#     out_dir: Path,
#     window_years: int = 20,
#     step_years: int = 1,
#     min_tokens: int = 10,
#     n_perm: int = 1000,
#     ci: float = 95.0,
#     seed: int | None = None,
#     plot: bool = True,
# ) -> Dict[str, pd.DataFrame]:
#     """Rolling similarity of each keyword to target_word with the
#     across-time permutation baseline. One CSV (and plot) per pair."""
#     out_dir = Path(out_dir)
#     out_dir.mkdir(parents=True, exist_ok=True)

#     results = {}
#     for i, kw in enumerate(k for k in keywords if k != target_word):
#         if kw not in embeddings:
#             print(f"Skipping '{kw}': not found in embeddings.")
#             continue

#         print(f"\nComputing similarity: '{target_word}' vs '{kw}'")
#         try:
#             df = keyword_similarity_permutation(
#                 embeddings=embeddings, occurrences=occurrences,
#                 target_word=target_word, keyword=kw,
#                 window_years=window_years, step_years=step_years,
#                 min_tokens=min_tokens, n_perm=n_perm, ci=ci,
#                 seed=None if seed is None else seed + i,
#             )
#             results[kw] = df

#             csv_path = (out_dir /
#                         f"sim_{target_word}_vs_{kw}"
#                         f"_w{window_years}_s{step_years}_permutation.csv")
#             df.to_csv(csv_path, index=False)
#             print(f"  Saved: {csv_path}")

#             if plot:
#                 plot_similarity_with_null(
#                     df=df, target_word=target_word, keyword=kw,
#                     out_dir=out_dir, window_years=window_years,
#                     step_years=step_years, min_tokens=min_tokens, ci=ci,
#                 )
#         except ValueError as e:
#             print(f"  Skipping '{kw}': {e}")

#     return results



# # ═══════════════════════════════════════════════════════════════
# #  Similarity of multiple keywords to a target word over time
# # ═══════════════════════════════════════════════════════════════

# def plot_target_similarity_over_time(prototypes, keywords, target_word, strategy_name):
#     if target_word not in prototypes:
#         print(f"'{target_word}' not found in prototypes")
#         return

#     target_protos = prototypes[target_word]
#     all_bins      = sorted(target_protos.keys())  # authoritative x-axis from target word
#     x_pos         = {tb: i for i, tb in enumerate(all_bins)}

#     fig, ax = plt.subplots(figsize=(10, 5))

#     for kw in keywords:
#         if kw == target_word or kw not in prototypes:
#             continue
#         kw_protos = prototypes[kw]

#         shared_bins = sorted(set(target_protos.keys()) & set(kw_protos.keys()))
#         if not shared_bins:
#             continue

#         sims = [
#             cosine_similarity(
#                 target_protos[tb].reshape(1, -1),
#                 kw_protos[tb].reshape(1, -1)
#             )[0][0]
#             for tb in shared_bins
#         ]

#         xs = [x_pos[tb] for tb in shared_bins]
#         ax.plot(xs, sims, marker='o', label=kw)

#     ax.set_xticks(range(len(all_bins)))
#     ax.set_xticklabels(all_bins, rotation=45, ha='right')
#     ax.set_xlabel('Time bin')
#     ax.set_ylabel(f'Cosine similarity to "{target_word}"')
#     ax.set_title(f'Similarity to "{target_word}" over time ({strategy_name})')
#     ax.legend()
#     ax.grid(alpha=0.3)
#     plt.tight_layout()
#     out_path = OUT_DIR / f"similarity_to_{target_word}_{strategy_name}.svg"
#     log.info(f"Saved plot to {out_path}")
#     plt.savefig(out_path, dpi=150, bbox_inches='tight')
#     plt.show()

# def plot_target_similarity_over_time_with_control(prototypes, keywords, target_word, strategy_name,
#                                       control_word=None):
#     if target_word not in prototypes:
#         print(f"'{target_word}' not found in prototypes")
#         return
#     if control_word and control_word not in prototypes:
#         print(f"Control word '{control_word}' not found in prototypes")
#         control_word = None

#     target_protos  = prototypes[target_word]
#     control_protos = prototypes.get(control_word, {}) if control_word else {}
#     all_bins       = sorted(set(list(target_protos.keys()) + list(control_protos.keys())))
#     x_pos          = {tb: i for i, tb in enumerate(all_bins)}
#     print(x_pos)

#     fig, ax  = plt.subplots(figsize=(10, 5))
#     colors   = plt.cm.tab10.colors  # one color per keyword, shared between target and control lines

#     for idx, kw in enumerate(kw for kw in keywords if kw != target_word and kw != control_word):
#         if kw not in prototypes:
#             continue

#         color     = colors[idx % len(colors)]
#         kw_protos = prototypes[kw]

#         # ── Target similarity line ──
#         shared_target = sorted(set(target_protos.keys()) & set(kw_protos.keys()))
#         print(shared_target)
#         if shared_target:
#             sims_target = [
#                 cosine_similarity(
#                     target_protos[tb].reshape(1, -1),
#                     kw_protos[tb].reshape(1, -1)
#                 )[0][0]
#                 for tb in shared_target
#             ]
#             ax.plot([x_pos[tb] for tb in shared_target], sims_target,
#                     marker='o', color=color, label=f'{kw} ~ {target_word}')

#         # ── Control similarity line (lighter shade) ──
#         if control_word and control_protos:
#             shared_control = sorted(set(control_protos.keys()) & set(kw_protos.keys()))
#             print(shared_control)
#             if shared_control:
#                 sims_control = [
#                     cosine_similarity(
#                         control_protos[tb].reshape(1, -1),
#                         kw_protos[tb].reshape(1, -1)
#                     )[0][0]
#                     for tb in shared_control
#                 ]
#                 ax.plot([x_pos[tb] for tb in shared_control], sims_control,
#                         marker='o', color=color, alpha=0.35,
#                         linestyle='--', label=f'{kw} ~ {control_word}')

#     ax.set_xticks(range(len(all_bins)))
#     ax.set_xticklabels(all_bins, rotation=45, ha='right')
#     ax.set_xlabel('Time bin')
#     ax.set_ylabel('Cosine similarity')
#     title = f'Similarity to "{target_word}"'
#     if control_word:
#         title += f' vs "{control_word}"'
#     ax.set_title(f'{title} ({strategy_name})')

#     handles, labels = ax.get_legend_handles_labels()
#     print(labels)

#     # Split into target and control groups — target lines were added first
#     target_handles,  target_labels  = handles[0::2], labels[0::2]
#     control_handles, control_labels = handles[1::2], labels[1::2]

#     ax.legend(
#         target_handles + control_handles,
#         target_labels  + control_labels,
#         fontsize=8, bbox_to_anchor=(1.02, 1), loc='upper left'
#     )
#     #ax.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc='upper left')
#     ax.grid(alpha=0.3)
#     plt.tight_layout()
#     out_path = OUT_DIR / f"similarity_to_{target_word}_{strategy_name}.svg"
#     log.info(f"Saved plot to {out_path}")
#     plt.savefig(out_path, dpi=150, bbox_inches='tight')
#     plt.show()


# def get_occurrences_of_time_bin(keyword, occurrences, time_bin, strategy_name, df):
#     occ = occurrences[keyword]
#     print(len(occurrences))
#     time_bins = rebucket(keyword, occurrences, strategy_name)
#     print(len(time_bins))
#     mask = time_bins == time_bin
#     print(len(mask))
#     passage_ids = [occ[i][0] for i,m in enumerate(mask) if m]
#     print(len(passage_ids))
#     return df[df["p_id"].isin(passage_ids)] 

# def word_analysis(all_prototypes, neighbors, word: str, strategy_name: str):
#     # Word-level
#     prt_df = prt_consecutive(all_prototypes, word, strategy_name)
#     plot_line(prt_df, word, strategy_name,'prt')
#     summary_df = make_summary(prt_df, word, strategy_name, 'prt')

#     mat = prt_matrix(all_prototypes, word)
#     plot_prt_heatmap(mat, word, strategy_name)

#     nn_df = get_neighbors(neighbors, word, strategy_name, top_n=30)
#     pivot_df = make_pivot_neighbors(nn_df, word, strategy_name)
#     return prt_df, mat, pivot_df

"""
Rolling Window Keyword Similarity to Target Word
=================================================
Computes cosine similarity between a target word's prototype and
other keywords' prototypes at each rolling window position.

Analogous to PRT but comparing two different keywords at each window
rather than the same keyword across consecutive windows.

For each window center:
    - Pool embeddings for target_word within [center-half, center+half]
    - Pool embeddings for each comparison keyword within same window
    - Compute cosine similarity between the two prototypes
    - Optionally bootstrap for confidence intervals

Plot modes:
    "combined": one plot per target word, all keywords as lines
    "pairwise": one plot per (target_word, keyword) pair
    "both":     produce both

Data structures:
    embeddings:  defaultdict(list) keyword -> List[np.ndarray (embed_dim,)]
    occurrences: defaultdict(list) keyword ->
                 List[(passage_id, token_id, doc_id, date_string)]
    Parallel: embeddings[keyword][i] <-> occurrences[keyword][i]

Dependencies:
    pip install numpy pandas matplotlib scikit-learn
"""



# ---------------------------------------------------------------------------
# Core: similarity between two keywords at each rolling window position
# ---------------------------------------------------------------------------

# def keyword_similarity_rolling(
#     embeddings: defaultdict,
#     occurrences: defaultdict,
#     target_word: str,
#     keyword: str,
#     window_years: int = 20,
#     step_years: int = 5,
#     min_tokens: int = 10,
#     bootstrap: bool = False,
#     n_iter: int = 1000,
#     ci: float = 95.0,
# ) -> pd.DataFrame:
#     """
#     Compute cosine similarity between target_word and keyword prototypes
#     at each rolling window position.

#     Windows are defined by the target_word's occurrence years — only
#     window positions where BOTH the target_word and the keyword have
#     at least min_tokens are included.

#     Args:
#         embeddings:     defaultdict(list) keyword -> List[np.ndarray]
#         occurrences:    defaultdict(list) keyword ->
#                         List[(passage_id, token_id, doc_id, date_string)]
#         target_word:    The reference word whose prototype is compared to.
#         keyword:        The comparison word.
#         window_years:   Total window width in years.
#         step_years:     Step between window centers in years.
#         min_tokens:     Minimum tokens required for BOTH words per window.
#         bootstrap:      If True, compute bootstrap CIs.
#         n_iter:         Bootstrap iterations.
#         ci:             CI width in percent.

#     Returns:
#         DataFrame with columns:
#             center,
#             similarity or (mean_similarity, ci_low, ci_high),
#             n_tokens_target, n_tokens_keyword
#     """
#     if target_word not in embeddings or keyword not in embeddings:
#         missing = [w for w in [target_word, keyword] if w not in embeddings]
#         raise ValueError(f"Missing embeddings for: {missing}")

#     # Extract years for both words
#     years_target  = np.array([extract_year(occ[3])
#                                for occ in occurrences[target_word]])
#     years_keyword = np.array([extract_year(occ[3])
#                                for occ in occurrences[keyword]])

#     emb_target  = np.stack(embeddings[target_word])
#     emb_keyword = np.stack(embeddings[keyword])

#     # Use union of both year ranges to define window centers
#     all_years    = np.concatenate([years_target, years_keyword])
#     corpus_start = int(all_years.min())
#     corpus_end   = int(all_years.max())
#     half         = window_years // 2

#     centers = list(range(
#         corpus_start + half,
#         corpus_end   - half + 1,
#         step_years,
#     ))

#     lo_ci = (100 - ci) / 2
#     hi_ci = 100 - lo_ci

#     # Collect valid windows where both words have enough tokens
#     windows = []
#     for center in centers:
#         mask_t = (years_target  >= center - half) & (years_target  <= center + half)
#         mask_k = (years_keyword >= center - half) & (years_keyword <= center + half)

#         pooled_t = emb_target[mask_t]
#         pooled_k = emb_keyword[mask_k]

#         if len(pooled_t) < min_tokens or len(pooled_k) < min_tokens:
#             continue

#         windows.append((center, pooled_t, pooled_k))

#     if not windows:
#         raise ValueError(
#             f"No valid windows found for '{target_word}' vs '{keyword}'. "
#             f"Lower min_tokens or increase window_years."
#         )

#     if bootstrap:
#         n = min(
#             min(len(pt), len(pk))
#             for _, pt, pk in windows
#         )

#     rows = []
#     for center, pooled_t, pooled_k in windows:

#         if not bootstrap:
#             proto_t = pooled_t.mean(axis=0)
#             proto_k = pooled_k.mean(axis=0)
#             sim = float(cosine_similarity(
#                 proto_t.reshape(1, -1),
#                 proto_k.reshape(1, -1)
#             )[0][0])
#             rows.append({
#                 "center":           center,
#                 "similarity":       sim,
#                 "n_tokens_target":  len(pooled_t),
#                 "n_tokens_keyword": len(pooled_k),
#             })

#         else:
#             sim_values = np.empty(n_iter)
#             for i in range(n_iter):
#                 idx_t = np.random.choice(len(pooled_t), size=n, replace=True)
#                 idx_k = np.random.choice(len(pooled_k), size=n, replace=True)
#                 proto_t = pooled_t[idx_t].mean(axis=0)
#                 proto_k = pooled_k[idx_k].mean(axis=0)
#                 sim_values[i] = float(cosine_similarity(
#                     proto_t.reshape(1, -1),
#                     proto_k.reshape(1, -1)
#                 )[0][0])

#             rows.append({
#                 "center":           center,
#                 "mean_similarity":  float(np.mean(sim_values)),
#                 "ci_low":           float(np.percentile(sim_values, lo_ci)),
#                 "ci_high":          float(np.percentile(sim_values, hi_ci)),
#                 "n_tokens_target":  len(pooled_t),
#                 "n_tokens_keyword": len(pooled_k),
#                 "n_samples":        n,
#             })

#     return pd.DataFrame(rows)


# # ---------------------------------------------------------------------------
# # Compute similarities for all keywords vs target
# # ---------------------------------------------------------------------------

# def compute_all_similarities(
#     embeddings: defaultdict,
#     occurrences: defaultdict,
#     target_word: str,
#     keywords: List[str],
#     out_dir: Path,
#     window_years: int = 20,
#     step_years: int = 5,
#     min_tokens: int = 10,
#     bootstrap: bool = False,
#     n_iter: int = 1000,
#     ci: float = 95.0,
# ) -> Dict[str, pd.DataFrame]:
#     """
#     Compute rolling similarity of each keyword to target_word.

#     Args:
#         keywords:   List of comparison keywords. target_word is
#                     automatically excluded if present.

#     Returns:
#         Dict mapping keyword -> DataFrame from keyword_similarity_rolling()
#     """
#     out_dir = Path(out_dir)
#     out_dir.mkdir(parents=True, exist_ok=True)

#     comparison_keywords = [kw for kw in keywords if kw != target_word]
#     results = {}
#     suffix  = "bootstrap" if bootstrap else "simple"

#     for kw in comparison_keywords:
#         if kw not in embeddings:
#             print(f"Skipping '{kw}': not found in embeddings.")
#             continue

#         print(f"\nComputing similarity: '{target_word}' vs '{kw}'")
#         try:
#             df = keyword_similarity_rolling(
#                 embeddings=embeddings,
#                 occurrences=occurrences,
#                 target_word=target_word,
#                 keyword=kw,
#                 window_years=window_years,
#                 step_years=step_years,
#                 min_tokens=min_tokens,
#                 bootstrap=bootstrap,
#                 n_iter=n_iter,
#                 ci=ci,
#             )
#             results[kw] = df

#             # Save per-pair CSV
#             csv_path = (out_dir /
#                         f"sim_{target_word}_vs_{kw}"
#                         f"_w{window_years}_s{step_years}_{suffix}.csv")
#             df.to_csv(csv_path, index=False)
#             print(f"  Saved: {csv_path}")

#         except ValueError as e:
#             print(f"  Skipping '{kw}': {e}")

#     return results


# # ---------------------------------------------------------------------------
# # Plotting
# # ---------------------------------------------------------------------------

# # Color cycle for multi-line plots
# _COLORS = [
#     "#2c7bb6", "#d7191c", "#1a9641", "#ff7f00",
#     "#984ea3", "#a65628", "#f781bf", "#999999",
# ]


# def plot_similarities(
#     results: Dict[str, pd.DataFrame],
#     target_word: str,
  
#     out_dir: Path,
#     window_years: int,
#     step_years: int,
#     bootstrap: bool = False,
#     mode: str = "both",
#     figsize_combined: Tuple[int, int] = (12, 5),
#     figsize_pairwise: Tuple[int, int] = (10, 4),
# ) -> None:
#     """
#     Plot keyword similarities to target_word over time.

#     Args:
#         results:        Dict from compute_all_similarities().
#                         keyword -> DataFrame with center, similarity/mean_similarity
#         target_word:    Reference word (used in titles and filenames).
       
#         out_dir:        Output directory.
#         window_years:   Used in plot title.
#         step_years:     Used in plot title.
#         bootstrap:      If True, plots confidence bands.
#         mode:           "combined": one plot, all keywords as lines.
#                         "pairwise": one plot per keyword.
#                         "both":     produce both.
#         figsize_combined: Figure size for combined plot.
#         figsize_pairwise: Figure size for each pairwise plot.
#     """
#     out_dir = Path(out_dir)
#     out_dir.mkdir(parents=True, exist_ok=True)

#     suffix   = "bootstrap" if bootstrap else "simple"
#     sim_col  = "mean_similarity" if bootstrap else "similarity"

#     if mode in ("combined", "both"):
#         _plot_combined(
#             results=results,
#             target_word=target_word,
           
#             out_dir=out_dir,
#             window_years=window_years,
#             step_years=step_years,
#             bootstrap=bootstrap,
#             sim_col=sim_col,
#             suffix=suffix,
#             figsize=figsize_combined,
#         )

#     if mode in ("pairwise", "both"):
#         for kw, df in results.items():
#             _plot_pairwise(
#                 df=df,
#                 target_word=target_word,
#                 keyword=kw,
               
#                 out_dir=out_dir,
#                 window_years=window_years,
#                 step_years=step_years,
#                 bootstrap=bootstrap,
#                 sim_col=sim_col,
#                 suffix=suffix,
#                 figsize=figsize_pairwise,
#                 color=_COLORS[0],
#             )


# def _plot_combined(
#     results: Dict[str, pd.DataFrame],
#     target_word: str,
#     out_dir: Path,
#     window_years: int,
#     step_years: int,
#     bootstrap: bool,
#     sim_col: str,
#     suffix: str,
#     figsize: Tuple[int, int],
# ) -> None:
#     """One plot with all keywords as separate lines."""

#     fig, ax = plt.subplots(figsize=figsize)

#     for i, (kw, df) in enumerate(results.items()):
#         color = _COLORS[i % len(_COLORS)]
#         x     = df["center"]

#         if bootstrap and "ci_low" in df.columns:
#             ax.fill_between(
#                 x, df["ci_low"], df["ci_high"],
#                 alpha=0.12, color=color,
#             )
#             ax.plot(x, df[sim_col], "o-", color=color,
#                     linewidth=1.5, markersize=3, label=kw)
#         else:
#             ax.plot(x, df[sim_col], "o-", color=color,
#                     linewidth=1.5, markersize=3, label=kw)

#     ax.set_xlabel("Window center year", fontsize=10)
#     ax.set_ylabel(f"Cosine similarity to '{target_word}'", fontsize=10)
#     ax.set_title(
#         f"Similarity to '{target_word}' over time"
#         f"(window={window_years}yr, step={step_years}yr)",
#         fontsize=10, pad=12,
#     )
#     ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
#     ax.grid(axis="y", linestyle="--", alpha=0.4)
#     ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)
#     ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
#     plt.tight_layout()

#     for ext in ("svg", "png"):
#         path = (out_dir /
#                 f"sim_to_{target_word}"
#                 f"_w{window_years}_s{step_years}_{suffix}_combined.{ext}")
#         fig.savefig(path, dpi=150, bbox_inches="tight")
#         print(f"Saved: {path}")
#     plt.show()


# def _plot_pairwise(
#     df: pd.DataFrame,
#     target_word: str,
#     keyword: str,
#     out_dir: Path,
#     window_years: int,
#     step_years: int,
#     bootstrap: bool,
#     sim_col: str,
#     suffix: str,
#     figsize: Tuple[int, int],
#     color: str,
# ) -> None:
#     """One plot for a single keyword vs target_word."""

#     fig, ax = plt.subplots(figsize=figsize)
#     x = df["center"]

#     if bootstrap and "ci_low" in df.columns:
#         ax.fill_between(
#             x, df["ci_low"], df["ci_high"],
#             alpha=0.2, color=color,
#             label=f"95% CI (n={df['n_samples'].iloc[0]})",
#         )
#         ax.plot(x, df[sim_col], "o-", color=color,
#                 linewidth=1.5, markersize=4, label=f"Mean similarity")
#     else:
#         ax.plot(x, df[sim_col], "o-", color=color,
#                 linewidth=1.5, markersize=4, label="Similarity")

#     ax.set_xlabel("Window center year", fontsize=10)
#     ax.set_ylabel(f"Cosine similarity to '{target_word}'", fontsize=10)
#     ax.set_title(
#         f"'{keyword}' similarity to '{target_word}'"
#         f"(window={window_years}yr, step={step_years}yr)",
#         fontsize=10, pad=12,
#     )
#     ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
#     ax.grid(axis="y", linestyle="--", alpha=0.4)
#     ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)
#     ax.legend(fontsize=8)
#     plt.tight_layout()

#     for ext in ("svg", "png"):
#         path = (out_dir /
#                 f"sim_{target_word}_vs_{keyword}"
#                 f"_w{window_years}_s{step_years}_{suffix}_pairwise.{ext}")
#         fig.savefig(path, dpi=150, bbox_inches="tight")
#         print(f"Saved: {path}")
#     plt.show()



def main():
    keywords = ["skin"]
    strategy_name = "10y"
    df = get_df()
    embeddings, occurrences = load_embeddings(df, combined=True)
    all_prototypes =  compute_all_prototypes(embeddings, occurrences, strategy_name, min_occ=10)
    neighbors = nearest_prototype_neighbors(all_prototypes, strategy_name, top_n=50)
        
    for word in keywords:
   
        kw_out_dir = OUT_DIR / "keywords" / word
        Path(kw_out_dir).mkdir(parents=True, exist_ok=True)

        # prt_df = prt_consecutive(all_prototypes, word, strategy_name)
        # plot_line(prt_df, word, strategy_name, metric='prt')

        # dl_drop = local_neighborhood_consecutive(all_prototypes, neighbors, keyword=word, strategy_name=strategy_name, missing_policy="drop", out_dir=kw_out_dir)
        # dl_zero = local_neighborhood_consecutive(all_prototypes, neighbors, keyword=word, strategy_name=strategy_name, missing_policy="zero", out_dir=kw_out_dir)
        # plot_line(dl_drop, word, strategy_name, metric='dl_drop')
        # plot_line(dl_zero, word, strategy_name, metric='dl_zero')

        #PRT as of 26/10/2026
        prt_df = prt_boundary_permutation(
            embeddings=embeddings,
            occurrences = occurrences,
            keyword = word,
            out_dir =kw_out_dir,
            half_window_years = 10,
            
            step_years  = 1,
            min_tokens  = 10,
            n_perm = 1000,
            ci  = 95.0,
            seed = None,
        )

        # word similarity as of 26/10/2026
        compute_all_similarities_permutation(
            embeddings = embeddings,
            occurrences = occurrences,
            target_word = "system",
            keywords=  ["nerve","nervous","stomach","air"],
            out_dir = kw_out_dir,
            window_years = 10,
            step_years = 1
        )

#         summary_df = make_summary(prt_df, word, strategy_name, 'prt')

# #         mat = prt_matrix(prototypes)

# #         plot_prt_heatmap(mat, word, strategy_name)

        # nn_df = get_neighbors(neighbors, word, strategy_name, top_n=25)
        # pivot_df = make_pivot_neighbors(nn_df, word, strategy_name)        
    # # summary_df = pd.read_csv(OUT_DIR / "summary_jsd_prt_all_keywords.csv")
    # # compare_keywords(summary_df, strategy_name, keywords)

    
    # plot_target_similarity_over_time(all_prototypes, keywords=keywords, target_word='fever', strategy_name=strategy_name)
    # keyword, time_bin, strategy_name = "sensibility", 1780, "5y"
    # x_df = get_occurrences_of_time_bin(keyword, occurrences, time_bin, strategy_name, df)
    # print(x_df.iloc[0]["text"], x_df.iloc[0]["imprint_date"])
    # print(x_df.iloc[1]["text"], x_df.iloc[1]["imprint_date"])

if __name__ == "__main__":
    main()