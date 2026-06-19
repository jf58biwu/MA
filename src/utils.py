import pandas as pd
from pathlib import Path
import pickle
import logging, warnings, sys
import json
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

# Base
BASE_DATA_DIR = Path("data/")
CACHE_DIR = Path('cache/')
OUT_DIR = Path("out/")
D3_VIS_DIR = Path("d3-vis")

# Data directories
RAW_PATH = BASE_DATA_DIR / "raw/"
PROCESSED_PATH = BASE_DATA_DIR / "processed/"
FINAL_PATH = BASE_DATA_DIR / "final/"

# Input data
DATA_DIR = RAW_PATH / "data/LMEMT-CD-CONTENTS/Digital_edition"
KEYWORD_PATH = RAW_PATH / "keywords.txt"

# Output directories
COLLOCATION_DIR = FINAL_PATH / "collocation/"
EMBEDDINGS_DIR = FINAL_PATH / "embeddings/"

# Output files
METADATA_PATH = PROCESSED_PATH / "metadata_LMEMT_extracted.csv"
TEXTS_PATH = PROCESSED_PATH / "cleaned_texts.csv"
FILTERED_CORPUS_PATH = PROCESSED_PATH / "filtered_corpus.pkl"
BOW_CORPUS_PATH = PROCESSED_PATH / "bow_corpus.pkl"
VOCABULARY_PATH = PROCESSED_PATH / "vocabulary.pkl"
GLOBAL_COUNTS_PATH = PROCESSED_PATH / "word_freq.csv"
PARAGRAPHS_PATH = PROCESSED_PATH / "paragraphs.json"

EMBEDDINGS_PATH = EMBEDDINGS_DIR / "embeddings.pkl"
OCCURRENCES_PATH = EMBEDDINGS_DIR / "occurrences.pkl"



Path(EMBEDDINGS_DIR).mkdir(parents=True, exist_ok=True)



def get_df():
    with open(PARAGRAPHS_PATH, "r", encoding="UTF-8") as f:
        texts = json.load(f)
    df = pd.DataFrame(texts)
    #passages, docs = list(df["text"]), list(df["doc_id"])
    metadata_df = pd.read_csv(METADATA_PATH)
    
    df_merged = pd.merge(df, metadata_df, left_on="doc_id", right_index=True)
    log.info(f"Loading dataframe with {len(df_merged)} rows and {len(df_merged.columns)} columns")
    return df_merged

def load_embeddings(df, combined=False):
    if not combined:
        embeddings_path = EMBEDDINGS_DIR / "embeddings.pkl"
        occurrences_path = EMBEDDINGS_DIR / "occurrences.pkl"
    else:
        embeddings_path = EMBEDDINGS_DIR / "combined_embeddings.pkl"
        occurrences_path = EMBEDDINGS_DIR / "combined_occurrences.pkl"
    try:
        with open(embeddings_path, 'rb') as f:
            embeddings = pickle.load(f)

        log.info(f"Loaded embeddings for {len(embeddings)} words")

        with open(occurrences_path, 'rb') as f:
            occurrences = pickle.load(f)

        # Build lookup once
        idx_to_date = df['imprint_date'].to_dict()  # index -> time_bin
        idx_to_doc = df['doc_id'].to_dict()

        # Then map over occurrences using doc_idx
        occurrences_with_bin = {
            word: [(passage_id, token_id, idx_to_doc.get(passage_id), idx_to_date.get(passage_id)) for passage_id, token_id in occ]
            for word, occ in occurrences.items()
        }

        log.info(f"Loaded occurrences for {len(occurrences_with_bin)} words")
    except Exception  as e:
        print(f"Error loading embeddings from {embeddings_path}")
    
    return embeddings, occurrences_with_bin

def get_time_bin(year_str, strategy):
    if len(year_str) == 9:
        year = (int(year_str[:4])+int(year_str[5:]))/2
    else:
        year = int(year_str[:4])
    
    time_period = int(strategy[:strategy.find("y")])
    if year == 1800:
        year = 1799
    return int(year - year % time_period)


def rebucket(word, occurrences, strategy_name):
    """
    Returns:
        frame_per_occurrence: np.array of frame labels, aligned with
                               embeddings[word] / cluster_labels[word]
    """
    
    occ = occurrences[word]
    frames = np.array([get_time_bin(o[3], strategy_name) for o in occ])
    return frames

def make_summary(df, keyword, strategy_name, metric):
    summary_path = OUT_DIR / f'summary_jsd_prt_all_keywords.csv'
    summary_rows = []
    for _, row in df.iterrows():
            summary_rows.append({
                'keyword': keyword, 'strategy': strategy_name,
                'frame_from': row['frame_from'], 'frame_to': row['frame_to'],
                'metric': metric, 'value': row[metric]
            })
    if summary_path.exists():
        existing_df = pd.read_csv(summary_path)
        new_summary_df = pd.concat([existing_df, pd.DataFrame(summary_rows)], ignore_index=True)
    else:
        new_summary_df = pd.DataFrame(summary_rows)

    new_summary_df.to_csv(summary_path, index=False)
    print(f"Summary saved to {summary_path} ({len(new_summary_df)} rows)")
    return new_summary_df

def compute_frequencies(occurrences, strategy_name):
    log.info(f"Computing frequencies for {len(occurrences)} words")
    freq_by_bin     = {}
    freq_total      = defaultdict(int)
    freq_by_bin_rel = {}

    # Compute bin totals across all words first
    bin_totals = defaultdict(int)
    for word, occ in occurrences.items():
        time_bins = rebucket(word, occurrences, strategy_name)
        #time_bins = [int(t) for t in time_bins]
        
        for _, time_bin in zip(occ, time_bins):
            bin_totals[time_bin] += 1

    for word, occ in occurrences.items():
        time_bins = rebucket(word, occurrences, strategy_name)
        freq_total[word]      = len(occ)
        freq_by_bin[word]     = defaultdict(int)
        freq_by_bin_rel[word] = {}

        for _, time_bin in zip(occ, time_bins):
            freq_by_bin[word][time_bin] += 1

        for time_bin, count in freq_by_bin[word].items():
            freq_by_bin_rel[word][time_bin] = count / bin_totals[time_bin]

    return freq_by_bin, freq_total, freq_by_bin_rel, bin_totals

def plot_bin_totals(bin_totals, strategy_name):
    bins   = sorted(bin_totals.keys())
    counts = [bin_totals[b] for b in bins]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(len(bins)), counts, color='#6eb5c8', edgecolor='none')
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels(bins, rotation=45, ha='right')
    ax.set_xlabel('Time Bin')
    ax.set_ylabel('Token Count')
    ax.set_title('Corpus size per time bin')
    plt.tight_layout()
    plt.savefig(OUT_DIR / f'bin_totals_{strategy_name}.svg', dpi=150, bbox_inches='tight')
   
    plt.show()

def plot_freq_per_bin(freq_by_bin, word, freq_total, strategy_name):
    word_freq = freq_by_bin[word]
    total_freq = freq_total[word]
    bins   = sorted(word_freq.keys())
    counts = [word_freq[b] for b in bins]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(len(bins)), counts, color='#6eb5c8', edgecolor='none')
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels(bins, rotation=45, ha='right')
    ax.set_xlabel('Time Bin')
    ax.set_ylabel('Term frequency')
    ax.set_title(f'Term frequency of {word} per time bin (total = {total_freq})')
    plt.tight_layout()
    plt.savefig(OUT_DIR / f'freq_by_bin_{word}_{strategy_name}.svg', dpi=150, bbox_inches='tight')
    plt.show()