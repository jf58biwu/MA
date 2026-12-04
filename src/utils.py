import pandas as pd
from pathlib import Path
import re
import numpy as np
from collections import defaultdict
import inspect, yaml
from config import OUT_DIR

import logging, warnings, sys
warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

def read_and_parse(filepath):
    with open(filepath, 'r') as f:
        lines = f.read().split('\n')
    
    items = []
    for line in lines:
        if not line.strip():
            continue
        for item in line.split(','):
            if item.strip():
                items.append(item.strip())
    
    wordlist = [item.lower() for item in items]
    print(f"Loaded {len(wordlist)} items")
    return wordlist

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
    summary_path = OUT_DIR / f'summary_jsd_prt_apd_all_keywords.csv'
    summary_rows = []
    if metric in ["jsd", "prt"]:
        for _, row in df.iterrows():
                summary_rows.append({
                    'keyword': keyword, 'strategy': strategy_name,
                    'frame_from': row['frame_from'], 'frame_to': row['frame_to'],
                    'metric': metric, 'value': row[metric]
                })
    elif metric == "apd":
        for _, row in df.iterrows():
                summary_rows.append({
                    'keyword': keyword, 'strategy': strategy_name,
                    'frame_from': row['frame'], 'frame_to': "",
                    'metric': metric, 'value': row[metric]
                })
    # Append avg
    summary_rows.append({'keyword': keyword, 'strategy': strategy_name,
                    'frame_from': "", 'frame_to': "",
                    'metric': f'avg_{metric}', 'value': df[metric].mean()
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

def read_doc_totals(path) -> pd.Series:
    """
    Documents in the whole corpus per decade, read from the stats CSV.

    Layout assumed (as in your snippet): the first column holds row labels,
    the other column headers each contain a 4-digit decade, and the LAST row
    holds the number of documents per decade.

    Returns a Series indexed by decade start (1950, 1960, ...).
    """
    stats = pd.read_csv(path)
    decades = pd.to_numeric(
        stats.columns[1:].str.extract(r"(\d{4})")[0], errors="coerce")
    if decades.isna().any():
        raise ValueError("Could not read a 4-digit year from every column "
                         f"header after the first: {list(stats.columns[1:])}")
    values = pd.to_numeric(stats.iloc[-1, 1:], errors="coerce").to_numpy()
    return pd.Series(values, index=decades.astype(int).to_numpy(),
                     name="total_docs")


#
# Plot freq per bin
#

def keyword_doc_frequencies(
    occurrences,
    keyword: str,
    path: Path,
    decade_width: int = 10,
    out_dir: Path | None = None, 
) -> pd.DataFrame:
    """
    Documents containing `word` per decade, in absolute and relative terms.

    Returns a DataFrame with one row per decade:
        decade
        n_docs         distinct documents with at least one occurrence
        total_docs     documents in the whole corpus in that decade
        rel_doc_freq   n_docs / total_docs, as a proportion (0-1)

    Decades where the word does not occur get n_docs = 0. A document with
    occurrences in several decades is counted in each of them.
    """
    total_docs = read_doc_totals(path)
    
    df = pd.DataFrame(
        [(extract_year(o[3]), o[2]) for o in occurrences[keyword]],
        columns=["year", "doc_id"])
    if df.empty:
        raise ValueError(f"No occurrences found for '{keyword}'.")

    df["decade"] = (df["year"] // decade_width) * decade_width
    df.loc[df["decade"] == 1800, "decade"] = 1790
    n_docs = df.groupby("decade")["doc_id"].nunique()

    missing = sorted(set(n_docs.index) - set(total_docs.index))
    if missing:
        print(f"WARNING: no corpus total for decades {missing}; "
              f"their relative frequencies are NaN.")

    decades = total_docs.index.union(n_docs.index)    # sorted union
    doc_df = pd.DataFrame({
        "n_docs":     n_docs.reindex(decades, fill_value=0),
        "total_docs": total_docs.reindex(decades),
    })
    doc_df["rel_doc_freq"] = doc_df["n_docs"] / doc_df["total_docs"].where(doc_df["total_docs"] > 0)
    doc_df.index.name = "decade"
    if out_dir:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        doc_df.to_csv(out_dir / f'{keyword}_doc_counts.csv', index=True)
    return doc_df.reset_index()

def extract_year(date_string: str) -> int:
    match = re.search(r"\d{4}", str(date_string))
    if not match:
        raise ValueError(f"No four-digit year found in: '{date_string}'")
    return int(match.group())

def load_params(path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    params = {}
    for section in cfg.values():
        params.update(section)
    return params

def kwargs_for(func, params):
    accepted = inspect.signature(func).parameters
    return {k: v for k, v in params.items() if k in accepted}
