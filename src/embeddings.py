
from transformers import AutoTokenizer, AutoModel
import torch
import numpy as np
from collections import defaultdict
from umap import UMAP
from sklearn.cluster import KMeans  # or HDBSCAN for variable cluster sizes
import matplotlib.pyplot as plt
from hdbscan import HDBSCAN
import json
import time
from datetime import timedelta
import pandas as pd
from huggingface_hub import login
from sklearn.decomposition import PCA
import os, pickle
import logging, warnings, sys


login(token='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')

MODEL_NAME = 'TurkuNLP/eccobert-base-cased-v1'


from config import EMBEDDINGS_PATH, GLOBAL_COUNTS_PATH, EMBEDDINGS_DIR, RAW_PATH, FINAL_PATH
from data_import import df_paragraphs as df
from utils import read_and_parse

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


log.info("Setup OK")

# Corpus statification
def map_to_bin(year_str: str):
    if len(year_str) == 9:
        year = (int(year_str[:4])+int(year_str[5:]))/2
    else:
        year = int(year_str[:4])
    if year == 1800:
        return 1780
    else:
        return int(year-year%20)
    


def get_wordlist(csv_path = GLOBAL_COUNTS_PATH, min_freq=10):
    df_counts = pd.read_csv(csv_path)
    df_counts = df_counts[df_counts['item'] != 'iii']
    wordlist = get_words_min_freq(df_counts, min_freq)
    log.info(f"Loaded word list from {GLOBAL_COUNTS_PATH}")
    return wordlist

def is_match(word, term_list):
    if word in term_list or not term_list:
        return word
    if word[-3:] == "ies":
        singular = word[:-3]+"y"
    elif word[-1] == "s":
        singular = word[:-1]
    else:
        singular = word
    if singular in term_list:
        return word
    else:
        return False
#is_match("skins",["puppy","dog","flowery","posies","humour", "skin"])
def get_words_min_freq(df, freq):
    return list(df[df["count"] >= freq]["item"])

def get_full_vector(pos, tokens):
    # Collect all subtoken indices belonging to this word
    indices = [pos]
    token = tokens[pos]
    #print(token)
    i = pos + 1
    while i < len(tokens) and tokens[i].startswith('##'):
        indices.append(i)
        token += tokens[i].strip("##")
        i += 1
    #print(indices, token)
    return indices, token

def get_match(word, term_list):
    if word in term_list or not term_list:
        return word
    if word[-3:] == "ies":
        singular = word[:-3]+"y"
    elif word[-1] == "s":
        singular = word[:-1]
    else:
        singular = word
    if singular in term_list:
        return singular
    else:
        return None


def embed_corpus(df, target_words=None, model_name=MODEL_NAME, layer=-2, out_dir=EMBEDDINGS_DIR):
    """
    Embed all occurrences of target_words in the corpus.
    
    Parameters:
        docs: list of strings (passages)
        target_words: set of words to collect embeddings for
        model_name: HuggingFace model identifier
        layer: which hidden layer to extract (-1 = last, -2 = second to last etc.)
        batch_size: passages to process at once
    
    Returns:
        embeddings: dict mapping term -> list of (embedding, doc_idx, token_position)
    """
    print(out_dir)
    embeddings_path = out_dir / "embeddings.pkl"
    occurrences_path =  out_dir / "occurrences.pkl"
    print(embeddings_path, occurrences_path)
    
    try:
        with open(embeddings_path, "rb") as f:
            embeddings = pickle.load(f)
        with open(occurrences_path, "rb") as f:
            occurrences = pickle.load(f)
        log.info(f"Loaded embeddings for {len(embeddings)} words and occurrences for {len(occurrences)} words")
        return embeddings, occurrences
    except:
        log.info(f"No embeddings found at {embeddings_path}, calculating embeddings...")
        start = time.time()
        
        
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name, output_hidden_states=True)
        model.eval()
        
        # Store all embeddings per type
        embeddings = defaultdict(list)
        occurrences = defaultdict(list)

        docs = list(df["text"])
        
        with torch.no_grad():
            for doc_idx, doc in enumerate(docs):
                if doc_idx%500 == 0:
                    print(f"Processing passage {doc_idx}/{len(docs)}")
                # Tokenize
                encoded = tokenizer(doc, return_tensors='pt', 
                                truncation=True, max_length=512,
                                return_offsets_mapping=True)
                
                # Forward pass
                output = model(**{k: v for k, v in encoded.items() 
                                if k != 'offset_mapping'})
                hidden_states = output.hidden_states  # tuple of (n_layers, seq_len, hidden_size)
                
                
                #layer_embeddings = torch.stack(hidden_states[-4:]).mean(dim=0)
                layer_embeddings = hidden_states[layer]
                
                # Map tokens back to words and collect target word embeddings
                tokens = tokenizer.convert_ids_to_tokens(encoded['input_ids'][0])
                token_idx = 0

                while token_idx < len(tokens):
                    
                    token = tokens[token_idx]

                    # Skip special tokens
                    if token in ['[CLS]', '[SEP]', '[PAD]']:
                        token_idx += 1
                        continue

                    # Reconstruct tokens
                    indices, full_token = get_full_vector(token_idx, tokens)
                    word = full_token.lower()
                    # Proceed at next full token
                    token_idx = indices[-1]+1
                    
                    
                    # Skip words not in target words
                    match = is_match(word, target_words)
                    

                    if match:
                        
                        # Average subtoken vectors
                        subtoken_vectors = layer_embeddings[0, indices, :]  # (n_subtokens, 768)
                        embedding = subtoken_vectors.mean(dim=0).numpy()
                        #print("Embed:", indices[0])
                        embedding = layer_embeddings[0, indices[0], :].numpy()

                        embeddings[match].append(embedding)
                        occurrences[match].append((doc_idx, indices[0]))

        # Build lookup once
        idx_to_date = df['imprint_date'].to_dict()  # index -> date
        idx_to_doc = df['doc_id'].to_dict() # index -> doc id

        # Then map over occurrences using doc_idx
        occurrences_with_bin = {
            word: [(passage_id, token_id, idx_to_doc.get(passage_id), idx_to_date.get(passage_id)) for passage_id, token_id in occ]
            for word, occ in occurrences.items()
        }
        
                    
        elapsed = time.time() - start
        print(f"Elapsed: {timedelta(seconds=int(elapsed))}")

        try:
            print(f"Writing data to {out_dir}")

            with open(embeddings_path, 'wb') as f:
                pickle.dump(embeddings, f)

            with open(occurrences_path, 'wb') as f:
                pickle.dump(occurrences_with_bin, f)

        except Exception as e:
            print("Error:", e)

        return embeddings, occurrences_with_bin

def combine(embeddings, occurrences, wordlist):
    log.info("Combining singular and plural tokens")
    combined_embeddings = defaultdict(list)
    for word, tokens in embeddings.items():
        match = get_match(word, wordlist)
        combined_embeddings[match].extend(tokens)

    combined_occurrences = defaultdict(list)
    for word, tokens in occurrences.items():
        match = get_match(word, wordlist)
        combined_occurrences[match].extend(tokens)

    
    out_path_embeddings = EMBEDDINGS_DIR / 'combined_embeddings.pkl'
    out_path_occurrences = EMBEDDINGS_DIR / 'combined_occurrences.pkl'
    
    try:
        with open(out_path_embeddings, 'wb') as f:
            pickle.dump(combined_embeddings, f)

        log.info(f"Written combined embeddings to {out_path_embeddings}")
    except Exception as e:
        print(f"An error occurred: {e}")

    try:
        with open(out_path_occurrences, 'wb') as f:
            pickle.dump(combined_occurrences, f)

        log.info(f"Written combined occurrences to {out_path_occurrences}")
    except Exception as e:
        print(f"An error occurred: {e}")

    return combined_embeddings, combined_occurrences

def main():
    log.info("=" * 70)
    log.info("  CONTEXTUALISED EMBEDDINGS")
    log.info("=" * 70)
    #df = get_df()
    #wordlist = get_wordlist()

    
    #embeddings, occurrences = embed_corpus(df=df, target_words = wordlist, out_path = EMBEDDINGS_PATH)

    keyword_path = RAW_PATH / "keywords_3.txt"
    wordlist = read_and_parse(keyword_path)
    print(wordlist[0])
    out_dir = FINAL_PATH / "embeddings_new"
    embeddings, occurrences = embed_corpus(df=df, target_words = wordlist, out_dir = out_dir)

    #combined_embeddings, combined_occurrences = combine(embeddings, occurrences, wordlist)
    #print(combined_occurrences["humour"][0])

if __name__ == "__main__":
    main()