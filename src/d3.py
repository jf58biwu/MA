"""
Export embeddings and their source texts with metadata as .json files for D3 visualizations (d3-vis/).
Produces:
1. d3-vis/token_embeddings_new_kmeans.json (Token embeddings with cluster information, source paragraphs and metadata for selected keywords)
2. d3-vis/prototypes.json (Decade-wise word prototype embeddings with n nearest neighbors)
3. d3-vis/paragraphs_docs_embeddings.json (Sentence embeddings used on paragaphs with paragraph text content and document text content including metadata)
"""

import seaborn as sns
from sklearn.decomposition import PCA
from umap import UMAP
import numpy as np
import json
import time
from datetime import timedelta

from utils import rebucket, compute_frequencies
from config import D3_VIS_DIR, KEYWORD_PATH_NEW
from prototypes import nearest_prototype_neighbors, compute_all_prototypes
from cluster_analysis import reduce_dimensions, compute_cluster_labels
from data_import import get_df, load_metadata_with_texts, load_sentence_embeddings, load_embeddings

def get_prototypes(embeddings, occurrences, strategy_name):

    prototypes = compute_all_prototypes(embeddings, occurrences, strategy_name)
    
    neighbors = nearest_prototype_neighbors(prototypes, strategy_name, top_n=50)
    
    return prototypes, neighbors


def export_prototypes_json(prototypes, neighbors, freq_by_bin, freq_total):
    

    start = time.time()
    all_bins = sorted(set(
        tb for word_bins in prototypes.values() for tb in word_bins
    ))

    # ── Fit PCA once on all vectors across all bins ───────────
    print("Fitting PCA on all vectors")
    all_words_all_bins = []  # list of (word, time_bin) in order
    all_vecs = []

    for time_bin in all_bins:
        for word, bins in prototypes.items():
            if time_bin in bins:
                all_words_all_bins.append((word, time_bin))
                all_vecs.append(prototypes[word][time_bin])

    pca     = PCA(n_components=2)
    vecs_2d = pca.fit_transform(np.array(all_vecs))

    # Index 2d positions by (word, time_bin) for easy lookup
    pos_lookup = {
        (word, time_bin): (float(vecs_2d[i, 0]), float(vecs_2d[i, 1]))
        for i, (word, time_bin) in enumerate(all_words_all_bins)
    }

    # ── Build JSON — structure unchanged ─────────────────────
    print("Building JSON")
    result = []

    for time_bin in all_bins:
        bin_words = [w for w, bins in prototypes.items() if time_bin in bins]

        words = []
        for word in bin_words:
            nbs = []
            if word in neighbors and time_bin in neighbors[word]:
                nbs = [{
                    "rank":       rank + 1,
                    "label":      nb_word,
                    "cosine_sim": float(sim)
                    }
                    for rank, (nb_word, sim) in enumerate(neighbors[word][time_bin])
                ]

            pos_x, pos_y = pos_lookup[(word, time_bin)]
            words.append({
                "id":         word,
                "pos_x":      pos_x,
                "pos_y":      pos_y,
                "freq":       freq_by_bin[word][time_bin],
                "freq_total": freq_total[word],
                "neighbors":  nbs
            })

        result.append({
            "time_bin": str(time_bin),
            "words":    words
        })
        print(f"Finished time bin {time_bin}")
        
    out_path = D3_VIS_DIR / "prototypes.json"
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)

    print(f"Exported {len(result)} bins to {out_path}")
    elapsed = time.time() - start
    print(f"Elapsed: {timedelta(seconds=int(elapsed))}")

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

def export_token_embeddings_json(embeddings, occurrences, df, keyword_list, strategy_name):
    words = []
    for i, keyword in enumerate(keyword_list):
        keyword_embeddings = np.array(embeddings[keyword])
       
        print(f"Processing keyword {i+1}/{len(keyword_list)} '{keyword}' with {len(keyword_embeddings)} token embeddings")
        
        if len(keyword_embeddings) <= 30:
            continue
        
        time_bins = rebucket(keyword, occurrences, strategy_name)
        occ = occurrences[keyword]
        vectors_2d = reduce_dimensions(embeddings, keyword, n_components=2, min_dist=0.1)
    
        labels = compute_cluster_labels(embeddings, keyword)
        
        tokens = []
        for i, token_vector in enumerate(vectors_2d):
            pos_x, pos_y = token_vector
            (passage_id, token_id, doc_id, _), time_bin = list(zip(occ, time_bins))[i]

            p = df.loc[df["p_id"] == passage_id]
            token_data = {
                "passage_id": int(passage_id),
                "token_id": int(token_id),
                "doc_id": int(doc_id),
                "time_bin": int(time_bin),
                "passage_text": str(p["text"].iloc[0]),
                "pos_x": float(pos_x),
                "pos_y": float(pos_y),
                "label": int(labels[i]),
                "title": str(p["title"].iloc[0]),
                "short_title": str(p["short_title"].iloc[0]),
                "imprint_date": str(p["imprint_date"].iloc[0]),
                "monography": str(p["monography"].iloc[0]),
                "author": str(p["author"].iloc[0]),
                "category": str(p["category"].iloc[0]),
            }
            tokens.append(token_data)
        word_data = {
            "word": keyword,
            "tokens": tokens
        }
        words.append(word_data)
    out_path = D3_VIS_DIR / "token_embeddings_new_kmeans.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(words, f, indent=2, ensure_ascii=False)
        
    return words

def export_paragraphs_json(df_paragraphs, df_texts, sentence_embeddings):
    reduced_embeddings = UMAP(n_neighbors=10, n_components=2, min_dist=0.0, metric='cosine').fit_transform(sentence_embeddings)
    vecs_2d = np.array(reduced_embeddings)
    df_paragraphs = df_paragraphs.replace([np.nan, np.inf, -np.inf], None)
    df_texts = df_texts.replace([np.nan, np.inf, -np.inf], None)
    df_paragraphs['pos_x'] = vecs_2d[:,0]
    df_paragraphs['pos_y'] = vecs_2d[:,1]
    
    result = {
        "paragraphs": df_paragraphs.to_dict(orient="records"),
        "documents":  df_texts.to_dict(orient="records"),
    }

    out_path = D3_VIS_DIR / "paragraphs_docs_with_embeddings_docid.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
        
    return result



def main():
    strategy_name = "10y"
    
    df = get_df()

    
    embeddings_combined, occurrences_combined = load_embeddings(df, combined=True)

    # --- Prototypes ----
    # prototypes, neighbors = get_prototypes(embeddings_combined, occurrences_combined, strategy_name)
    # freq_by_bin, freq_total, freq_by_bin_rel, bin_totals = compute_frequencies(occurrences_combined, strategy_name)
    # export_prototypes_json(prototypes, neighbors, freq_by_bin, freq_total)
    
    # --- Token embeddings  ----
    # keywords = read_and_parse(KEYWORD_PATH_NEW)
    # export_token_embeddings_json(embeddings_combined, occurrences_combined, df, keywords, strategy_name)

    # --- Corpus explorer  ----
    df_texts = load_metadata_with_texts()
    sentence_embeddings = load_sentence_embeddings()
    result = export_paragraphs_json(df, df_texts, sentence_embeddings)


if __name__ == "__main__":
    main()