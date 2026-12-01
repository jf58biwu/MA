import pandas as pd
from pathlib import Path
import pickle
import logging, warnings, sys
import json
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt

from config import PARAGRAPHS_PATH, METADATA_PATH, TEXTS_PATH, EMBEDDINGS_DIR
from utils import log

def get_df():
    with open(PARAGRAPHS_PATH, "r", encoding="UTF-8") as f:
        texts = json.load(f)
    df = pd.DataFrame(texts)
    #passages, docs = list(df["text"]), list(df["doc_id"])
    metadata_df = pd.read_csv(METADATA_PATH)
    
    df_merged = pd.merge(df, metadata_df[["filename","title", "short_title", "author", "imprint_date", "imprint_place", "category", "monography"]], left_on="doc_id", right_index=True)
    log.info(f"Loading dataframe with {len(df_merged)} rows and {len(df_merged.columns)} columns")
    return df_merged

def load_metadata_with_texts():

    text_df = pd.read_csv(TEXTS_PATH)
    
    metadata_df = pd.read_csv(METADATA_PATH)
    metadata_df['doc_id'] = metadata_df.index
    merged = pd.merge(text_df, metadata_df[["filename","doc_id","title", "short_title", "author", "imprint_date", "imprint_place", "category", "genre", "monography"]], on="filename")
    
    log.info(f"Loaded df with texts and metadata of length {len(merged)}")

    return merged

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

def load_sentence_embeddings():
    data_path = EMBEDDINGS_DIR / "sentence_embeddings_all.pkl"
    try:
        with open(data_path, 'rb') as f:
            embeddings = pickle.load(f)
            log.info(f"Loaded {len(embeddings)} sentence embeddings")
    except Exception  as e:
        print(f"Error loading embeddings from {data_path}")
    return embeddings

        

# df_paragraphs = get_df()
# df_texts = load_metadata_with_texts()
# embeddings, occurrences = load_embeddings(df_paragraphs)
# sentence_embeddings = load_sentence_embeddings()
# sentence embeddings = ...