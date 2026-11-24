#%pip install scipy
import scipy
import numpy as np
from collections import Counter
from scipy import sparse
from scipy.sparse import lil_matrix, csr_matrix
from typing import List, Dict, Set, Tuple
import json, os
import pandas as pd
from pathlib import Path
import spacy
import numpy as np
import pickle
from collections import defaultdict
from scipy.sparse import lil_matrix, csr_matrix
from typing import Dict, List, Set

from scipy.sparse import save_npz, load_npz

from utils import PROCESSED_PATH, FILTERED_CORPUS_PATH, METADATA_PATH, VOCABULARY_PATH, FINAL_PATH, COLLOCATION_DIR, GLOBAL_COUNTS_PATH, TEXTS_PATH, OUT_DIR
from utils import get_time_bin, log

"""
Sliding Window Co-occurrence Matrix
=====================================
Replaces or complements the passage-level co-occurrence matrix
with a token-level sliding window approach.

A co-occurrence is counted when two tokens appear within a window
of max n tokens of each other, within the same passage.
The window never crosses passage boundaries.

Two weighting modes:
    "flat":     all pairs within window count equally (weight = 1)
    "distance": pairs weighted by 1/distance, so tokens closer
                together contribute more than distant ones

This can be passed to compute_ppmi() from cooccurrence.py unchanged,
since it produces a matrix of identical format.

Dependencies:
    pip install scipy numpy
"""

# ---------------------------------------------------------------------------
# Sliding window co-occurrence matrix
# ---------------------------------------------------------------------------

def build_sliding_window_matrix(
    bin_docs: List[List[str]],
    global_vocabulary: Dict[str, int],
    
    window_size: int = 5,
    
) -> csr_matrix:
    """
    Build a sparse co-occurrence matrix using a sliding token window.

    For each token in a passage, all tokens within window_size positions
    to the left and right are counted as co-occurring. The window never
    crosses passage boundaries.

    Weighting modes:
        "flat":     co-occurrence weight is always 1.0, regardless
                    of how far apart the two tokens are within
                    the window. Standard in most co-occurrence work.
        "distance": co-occurrence weight is 1/distance, where distance
                    is the number of positions between the two tokens.
                    Tokens 1 apart get weight 1.0, tokens 2 apart get
                    0.5, tokens 5 apart get 0.2, etc.
                    Used in word2vec-style work and gives more weight
                    to immediate syntactic neighbours.

    The window is symmetric: for a window_size of 5, each token looks
    5 positions to the left and 5 to the right.

    Args:
        bin_docs:           List of token lists, one per passage.
                            Tokens should already be cleaned and
                            filtered by the text cleaning pipeline.
        global_vocabulary:  Dict mapping term -> global matrix index.
                            Ensures consistent indices across bins.
        
        window_size:        Maximum distance (in tokens) between two
                            tokens for them to count as co-occurring.
                            Typical values: 2 (syntactic), 5 (semantic),
                            10+ (discursive/topical).
        weighting:          "flat" or "distance". See above.

    Returns:
        Symmetric sparse CSR matrix of shape (vocab_size, vocab_size)
        with co-occurrence counts or weighted counts.
        Same format as build_cooccurrence_matrix() — compatible with
        compute_ppmi() from cooccurrence.py.
    """
    
    vocab_size = len(global_vocabulary)
    matrix = lil_matrix((vocab_size, vocab_size), dtype=np.float32)
    total_passages = len(bin_docs)
    total_cooccurrences = 0

    for doc_idx, doc in enumerate(bin_docs):
        for pos_i, token_i in enumerate(doc):
            if token_i not in global_vocabulary:
                continue
            idx_i = global_vocabulary[token_i]

            for pos_j, token_j in enumerate(doc[pos_i + 1:], start=pos_i + 1):
                if token_j not in global_vocabulary:
                    continue

                distance = pos_j - pos_i  # always positive

                if distance > window_size:
                    break  # all further tokens are even further away

                idx_j = global_vocabulary[token_j]
                weight = 1.0

                # Symmetric update
                matrix[idx_i, idx_j] += weight
                matrix[idx_j, idx_i] += weight
                total_cooccurrences += 1

    print(f"Sliding window matrix built:")
    print(f"  Passages processed: {total_passages}")
    print(f"  Window size:        ±{window_size} tokens")
    #print(f"  Weighting:          {weighting}")
    print(f"  Co-occurrence pairs counted: {total_cooccurrences}")
    print(f"  Non-zero cells:     {matrix.nnz}")

    return matrix.tocsr()

def compute_ppmi(cooc_matrix, alpha=0.75):
    """
    After Levy et al.
    Compute smoothed PPMI matrix from a sparse co-occurrence matrix.
    
    Parameters:
        cooc_matrix: scipy.sparse.csr_matrix of shape (|VW|, |VC|)
        alpha: smoothing exponent for context distribution (default 0.75)
    
    Returns:
        ppmi_matrix: scipy.sparse.csr_matrix of smoothed PPMI values
    """
    # Convert to CSR if not already (ensures efficient row/col operations)
    cooc_matrix = cooc_matrix.tocsr()
    
    # Marginal sums — .sum() on sparse returns np.matrix, flatten to 1D array
    row_marginals = np.asarray(cooc_matrix.sum(axis=1)).flatten()  # #(w)
    col_marginals = np.asarray(cooc_matrix.sum(axis=0)).flatten()  # #(c)
    
    # Grand total
    D = cooc_matrix.sum()
    
    # Smoothed context distribution
    col_marginals_alpha = col_marginals ** alpha
    col_marginals_alpha_sum = col_marginals_alpha.sum()
    P_alpha_c = col_marginals_alpha / col_marginals_alpha_sum

    # P(w)
    P_w = row_marginals / D  # shape: (|VW|,)

    # Work only on non-zero entries to avoid dense operations
    # Convert to COO format to access row/col indices of non-zero cells
    cooc_coo = cooc_matrix.tocoo()
    rows = cooc_coo.row
    cols = cooc_coo.col
    data = cooc_coo.data

    # Compute PMI only for non-zero entries
    P_wc = data / D
    denominator = P_w[rows] * P_alpha_c[cols]

    pmi_values = np.log(P_wc / denominator)

    # PPMI: floor at 0, keeping sparsity (negative values become 0 = dropped)
    positive_mask = pmi_values > 0
    ppmi_matrix = sparse.csr_matrix(
        (pmi_values[positive_mask], (rows[positive_mask], cols[positive_mask])),
        shape=cooc_matrix.shape
    )

    return ppmi_matrix


def process_time_bins(binned_corpus, global_vocabulary, window_size, out_path):
    
    for time_bin, bin_docs in binned_corpus.items():
        print(f"Processing time bin {time_bin} with {len(bin_docs)} documents...")

        # Make cooccurrence matrix
        cooc_matrix = build_sliding_window_matrix(
            bin_docs, 
            global_vocabulary,  
            window_size = window_size,
        )
        cooc_output_path = f"{out_path}/cooc_{time_bin}.npz"
        save_npz(cooc_output_path, cooc_matrix)
        print(f"Saved co-occurrence matrix of shape {cooc_matrix.shape} for time bin {time_bin} to {cooc_output_path}.")

        # Calculate PPMI
        ppmi_smoothed = compute_ppmi(cooc_matrix, alpha=0.75)
        ppmi_output_path = f"{out_path}/ppmi_{time_bin}.npz"
        save_npz(ppmi_output_path, ppmi_smoothed)
        print(f"Saved ppmi matrix of shape {ppmi_smoothed.shape} for time bin {time_bin} to {ppmi_output_path}.")

    print("Done")

def load_global_top_terms(freq_csv_path: Path, top_k: int = 100) -> List[str]:
    """
    Load term frequencies from a CSV with columns 'item' and 'count',
    and return the set of the top_k most frequent terms globally.
    """
    df = pd.read_csv(freq_csv_path)
    return list(
        df.sort_values("count", ascending=False)
        .head(top_k)["item"]
    )


def get_top_associates(
    term: str,
    ppmi_matrices: Dict[int, csr_matrix],
    idx_to_term: Dict[int, str],
    term_to_idx: Dict[str, int],
    n: int = 20,
    exclude_terms: List[str] = [],
) -> pd.DataFrame | None:
    """
    Return the top-n associates of a target term by PPMI score.

    Use this to inspect the co-occurrence neighbourhood of your
    target words and verify the matrix is working as expected.

    Args:
        term:           Target term to look up.
        ppmi_matrix:    PPMI-weighted sparse matrix.
        idx_to_term:    Dict mapping matrix index -> term.
        term_to_idx:    Dict mapping term -> matrix index.
        n:              Number of top associates to return.
        exclude_terms:  Optional set of terms to zero out before
                        ranking (e.g. globally high-frequency terms).

    Returns:
        List of (term, ppmi_score) tuples, sorted descending by score.
    """
    rows = []
    idx = term_to_idx[term]
    if term not in term_to_idx:
            print(f"'{term}' not found in vocabulary.")
            return None

    for time_bin, ppmi_matrix in sorted(ppmi_matrices.items()):
        

        
        row = np.asarray(ppmi_matrix[idx].todense()).flatten()
        

        if exclude_terms:
            exclude_indices = [
                term_to_idx[t] for t in exclude_terms if t in term_to_idx
            ]
            row = row.copy()  # don't mutate the original matrix's data
            row[exclude_indices] = 0

        
        top_indices = np.argsort(row)[::-1][:n]
        
        for rank, i in enumerate(top_indices, 1):
            # if row[i] == 0:
            #     continue
            rows.append({'time_bin': time_bin, 'rank': rank, 'term': idx_to_term[i], 'value': float(row[i])})
            
    df = pd.DataFrame(rows)  
    out_path = OUT_DIR / f"{term}_collocation.csv"
    df.to_csv(out_path, index=False);
    return df
    

def load_corpus():
    try:
        with open(FILTERED_CORPUS_PATH, "rb") as f:
            filtered_corpus = pickle.load(f)
            log.info(f"Loaded corpus of length {len(filtered_corpus)}")

    except Exception as e:
        print(f"An error occurred: {e}")

    try:
        df = pd.read_csv(METADATA_PATH)
        log.info(f"Loaded data frame of length {len(df)}")
    except Exception as e:
        print(f"An error occurred: {e}")
    return filtered_corpus, df

def load_metadata_with_texts():

    text_df = pd.read_csv(TEXTS_PATH)
    metadata_df = pd.read_csv(METADATA_PATH)
    merged = pd.merge(text_df, metadata_df[["filename","imprint_date", "category", "genre"]], on="filename")
    log.info(f"Loaded df with texts and metadata of length {len(merged)}")

    return merged


def load_vocabulary():
    try:
        with open(VOCABULARY_PATH, "rb") as f:
            vocabulary = pickle.load(f)

        term_to_idx = {term: idx for idx, term in enumerate(vocabulary)}
        idx_to_term = {idx: term for idx, term in enumerate(vocabulary)}
        log.info(f"Loaded voabulary of size {len(vocabulary)}")
    except Exception as e:
        print(f"Couldn't load vocabulary: {e}")
    return vocabulary, term_to_idx, idx_to_term



def bin_corpus(filtered_docs, df, strategy):
    log.info(f"Binning corpus of length {len(filtered_docs)}, using df of length {len(df)}")
    time_bins = [get_time_bin(year_str, strategy) for year_str in list(df["imprint_date"])]
    log.info(f"Calculated {len(time_bins)} time bins")
    # Step 4: Organise by time bin
    binned_corpus: Dict[int, List[List[str]]] = {}
    for tokens, time_bin in zip(filtered_docs, time_bins):
        if time_bin not in binned_corpus:
            binned_corpus[time_bin] = []
        binned_corpus[time_bin].append(tokens)

    # Report bin sizes for inspection
    print("\nDocuments per time bin:")
    for bin_label, bin_docs in sorted(binned_corpus.items()):
        total_tokens = sum(len(doc) for doc in bin_docs)
        print(f"  {bin_label}: {len(bin_docs)} documents, "
                f"{total_tokens} tokens")
    sorted_corpus = dict(sorted(binned_corpus.items()))

    out_path = PROCESSED_PATH / f"binned_corpus_{strategy}.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(sorted_corpus, f)

    return sorted_corpus

def load_cooc_ppmi(binned_corpus, term_to_idx, strategy_name, window_size=5):
    out_path = FINAL_PATH / "collocation" / strategy_name

    try:

        ppmi = {
            int(f.stem[len("ppmi_"):]): load_npz(f)
            for f in out_path.glob("ppmi_*.npz")
        }

        cooc = {
            int(f.stem[len("cooc_"):]): load_npz(f)
            for f in out_path.glob("cooc_*.npz")
        }
        log.info(f"Loaded matrices with length {len(ppmi)}, {len(cooc)} from {out_path}")
       
    except Exception as e:
        print(f"Error loading matrices: {e}")
        cooc, ppmi = make_cooc_ppmi_matrices(binned_corpus, term_to_idx, strategy_name, window_size=5)

    if len(ppmi) == 0 or len(cooc) == 0:
        cooc, ppmi = make_cooc_ppmi_matrices(binned_corpus, term_to_idx, strategy_name, window_size=5)


    return cooc, ppmi


def make_cooc_ppmi_matrices(binned_corpus, term_to_idx, strategy_name, window_size=5):
    
    out_path = FINAL_PATH / "collocation" / strategy_name
    Path(out_path).mkdir(parents=True, exist_ok=True)
    
    process_time_bins(binned_corpus, term_to_idx, window_size, out_path)

    cooc, ppmi = load_cooc_ppmi(binned_corpus, term_to_idx, strategy_name, window_size=5)
    return cooc, ppmi







from collections import Counter
import itertools

def extract_top_ngrams(binned_corpus, n=2, top_k=20, search_term=None, position="first"):
    """
    Extract most frequent n-grams globally and per time bin from a pre-tokenized
    binned_corpus (as produced by bin_corpus): Dict[time_bin, List[List[str]]].

    If `search_term` is provided, only n-grams containing that term are kept,
    and top_k is selected from that filtered set (not from the unfiltered top n-grams).

    position controls where `search_term` must appear in the n-gram:
        "first" -> term must be the first token, e.g. "medical _"
        "last"  -> term must be the last token, e.g. "_ medical"
        "any"   -> term can appear anywhere in the n-gram
    """

    def make_ngrams(tokens, n):
        return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]

    def matches_term(gram, term, position):
        if term is None:
            return True
        term = term.lower()
        if position == "first":
            return gram[0] == term
        elif position == "last":
            return gram[-1] == term
        else:  # "any"
            return term in gram

    def count_ngrams(token_lists):
        counter = Counter()
        for tokens in token_lists:
            grams = make_ngrams(tokens, n)
            if search_term is not None:
                grams = [g for g in grams if matches_term(g, search_term, position)]
            counter.update(grams)
        return counter

    suffix = f"_{search_term}" if search_term else ""

    # ── Global ──
    all_docs = itertools.chain.from_iterable(binned_corpus.values())
    global_counter = count_ngrams(all_docs)
    global_top = pd.DataFrame(
        [(" ".join(gram), count) for gram, count in global_counter.most_common(top_k)],
        columns=["ngram", "count"]
    ).sort_values("count", ascending=False).reset_index(drop=True)
    global_top.to_csv(OUT_DIR / f"global_top_ngrams_{n}{suffix}.csv", index=False)

    # ── Per time bin ──
    rows = []
    for time_bin, docs in sorted(binned_corpus.items()):
        log.info(f"Processing {time_bin}")
        bin_counter = count_ngrams(docs)
        for gram, count in bin_counter.most_common(top_k):
            rows.append({"time_bin": time_bin, "ngram": " ".join(gram), "count": count})

    by_bin_top = pd.DataFrame(rows)
    by_bin_top.to_csv(OUT_DIR / f"by_bin_top_ngrams_{n}{suffix}.csv", index=False)

    return global_top, by_bin_top



def main():
    log.info("=" * 70)
    log.info("  COLLOCATION ANALYSIS")
    log.info("=" * 70)
    word = "humour"
    strategy_name = "5y"
    time_bin = 1790
    filtered_docs, df = load_corpus()
    vocabulary, term_to_idx, idx_to_term = load_vocabulary()
    binned_corpus = bin_corpus(filtered_docs, df, strategy_name)
    cooc, ppmi = load_cooc_ppmi(binned_corpus, term_to_idx, strategy_name=strategy_name, window_size=5)
    # log.info(f"Top associates for {word}, {strategy_name}")
    # top_terms = load_global_top_terms(GLOBAL_COUNTS_PATH, top_k=100)

    # top_associates_df = get_top_associates(word, cooc, idx_to_term, term_to_idx, n=25, exclude_terms=top_terms)
    # if top_associates_df is not None:
    #     print(top_associates_df.head(10))
    
    global_top, by_bin_top = extract_top_ngrams(
    binned_corpus, n=2, top_k=20, search_term="nervous", position="first"
)
    texts_with_meta_df = load_metadata_with_texts()
    # global_top, by_bin_top = extract_top_ngrams(texts_with_meta_df, strategy='20y', n=2, top_k=20, remove_stop=True, remove_punct=True)
    # print(by_bin_top)
    # print(global_top)

if __name__ == "__main__":
    main()