
# from transformers import AutoTokenizer, AutoModel
# import torch
# from collections import defaultdict
# import time
# from datetime import timedelta
# import pandas as pd
# from huggingface_hub import login
# import os, pickle
# from dotenv import load_dotenv

# from utils import log
# from config import GLOBAL_COUNTS_PATH, EMBEDDINGS_DIR, RAW_PATH, FINAL_PATH
# from data_import import get_df
# from utils import read_and_parse

# load_dotenv()  # reads .env from the current directory (or parents)

# token = os.getenv("LOGIN_TOKEN")
# if token is None:
#     raise RuntimeError("LOGIN_TOKEN is not set")
# login(token=token)
# MODEL_NAME = 'TurkuNLP/eccobert-base-cased-v1'

# log.info("Setup OK")


# def get_wordlist(csv_path = GLOBAL_COUNTS_PATH, min_freq=10):
#     df_counts = pd.read_csv(csv_path)
#     df_counts = df_counts[df_counts['item'] != 'iii']
#     wordlist = get_words_min_freq(df_counts, min_freq)
#     log.info(f"Loaded word list from {csv_path}")
#     return wordlist

# def is_match(word, term_list):
#     if word in term_list or not term_list:
#         return word
#     if word[-3:] == "ies":
#         singular = word[:-3]+"y"
#     elif word[-1] == "s":
#         singular = word[:-1]
#     else:
#         singular = word
#     if singular in term_list:
#         return word
#     else:
#         return False
# #is_match("skins",["puppy","dog","flowery","posies","humour", "skin"])
# def get_words_min_freq(df, freq):
#     return list(df[df["count"] >= freq]["item"])

# def get_full_vector(pos, tokens):
#     # Collect all subtoken indices belonging to this word
#     indices = [pos]
#     token = tokens[pos]
#     #print(token)
#     i = pos + 1
#     while i < len(tokens) and tokens[i].startswith('##'):
#         indices.append(i)
#         token += tokens[i].strip("##")
#         i += 1
#     #print(indices, token)
#     return indices, token

# def get_match(word, term_list):
#     if word in term_list or not term_list:
#         return word
#     if word[-3:] == "ies":
#         singular = word[:-3]+"y"
#     elif word[-1] == "s":
#         singular = word[:-1]
#     else:
#         singular = word
#     if singular in term_list:
#         return singular
#     else:
#         return None


# def embed_corpus(df, target_words=None, model_name=MODEL_NAME, layer=-2, out_dir=EMBEDDINGS_DIR):
#     """
#     Embed all occurrences of target_words in the corpus.
    
#     Parameters:
#         docs: list of strings (passages)
#         target_words: set of words to collect embeddings for
#         model_name: HuggingFace model identifier
#         layer: which hidden layer to extract (-1 = last, -2 = second to last etc.)
#         batch_size: passages to process at once
    
#     Returns:
#         embeddings: dict mapping term -> list of (embedding, doc_idx, token_position)
#     """
#     print(out_dir)
#     embeddings_path = out_dir / "embeddings.pkl"
#     occurrences_path =  out_dir / "occurrences.pkl"
#     print(embeddings_path, occurrences_path)
    
#     try:
#         with open(embeddings_path, "rb") as f:
#             embeddings = pickle.load(f)
#         with open(occurrences_path, "rb") as f:
#             occurrences = pickle.load(f)
#         log.info(f"Loaded embeddings for {len(embeddings)} words and occurrences for {len(occurrences)} words")
#         return embeddings, occurrences
#     except:
#         log.info(f"No embeddings found at {embeddings_path}, calculating embeddings...")
#         start = time.time()
        
        
#         tokenizer = AutoTokenizer.from_pretrained(model_name)
#         model = AutoModel.from_pretrained(model_name, output_hidden_states=True)
#         model.eval()
        
#         # Store all embeddings per type
#         embeddings = defaultdict(list)
#         occurrences = defaultdict(list)

#         docs = list(df["text"])
        
#         with torch.no_grad():
#             for doc_idx, doc in enumerate(docs):
#                 if doc_idx%500 == 0:
#                     print(f"Processing passage {doc_idx}/{len(docs)}")
#                 # Tokenize
#                 encoded = tokenizer(doc, return_tensors='pt', 
#                                 truncation=True, max_length=512,
#                                 return_offsets_mapping=True)
                
#                 # Forward pass
#                 output = model(**{k: v for k, v in encoded.items() 
#                                 if k != 'offset_mapping'})
#                 hidden_states = output.hidden_states  # tuple of (n_layers, seq_len, hidden_size)
                
                
#                 #layer_embeddings = torch.stack(hidden_states[-4:]).mean(dim=0)
#                 layer_embeddings = hidden_states[layer]
                
#                 # Map tokens back to words and collect target word embeddings
#                 tokens = tokenizer.convert_ids_to_tokens(encoded['input_ids'][0])
#                 token_idx = 0

#                 while token_idx < len(tokens):
                    
#                     token = tokens[token_idx]

#                     # Skip special tokens
#                     if token in ['[CLS]', '[SEP]', '[PAD]']:
#                         token_idx += 1
#                         continue

#                     # Reconstruct tokens
#                     indices, full_token = get_full_vector(token_idx, tokens)
#                     word = full_token.lower()
#                     # Proceed at next full token
#                     token_idx = indices[-1]+1
                    
                    
#                     # Skip words not in target words
#                     match = is_match(word, target_words)
                    

#                     if match:
                        
#                         # Average subtoken vectors
#                         subtoken_vectors = layer_embeddings[0, indices, :]  # (n_subtokens, 768)
#                         embedding = subtoken_vectors.mean(dim=0).numpy()
#                         #print("Embed:", indices[0])
#                         embedding = layer_embeddings[0, indices[0], :].numpy()

#                         embeddings[match].append(embedding)
#                         occurrences[match].append((doc_idx, indices[0]))

#         # Build lookup once
#         idx_to_date = df['imprint_date'].to_dict()  # index -> date
#         idx_to_doc = df['doc_id'].to_dict() # index -> doc id

#         # Then map over occurrences using doc_idx
#         occurrences_with_bin = {
#             word: [(passage_id, token_id, idx_to_doc.get(passage_id), idx_to_date.get(passage_id)) for passage_id, token_id in occ]
#             for word, occ in occurrences.items()
#         }
        
                    
#         elapsed = time.time() - start
#         print(f"Elapsed: {timedelta(seconds=int(elapsed))}")

#         try:
#             print(f"Writing data to {out_dir}")

#             with open(embeddings_path, 'wb') as f:
#                 pickle.dump(embeddings, f)

#             with open(occurrences_path, 'wb') as f:
#                 pickle.dump(occurrences_with_bin, f)

#         except Exception as e:
#             print("Error:", e)

#         return embeddings, occurrences_with_bin

# def combine(embeddings, occurrences, wordlist):
#     log.info("Combining singular and plural tokens")
#     combined_embeddings = defaultdict(list)
#     for word, tokens in embeddings.items():
#         match = get_match(word, wordlist)
#         combined_embeddings[match].extend(tokens)

#     combined_occurrences = defaultdict(list)
#     for word, tokens in occurrences.items():
#         match = get_match(word, wordlist)
#         combined_occurrences[match].extend(tokens)

    
#     out_path_embeddings = EMBEDDINGS_DIR / 'combined_embeddings_test.pkl'
#     out_path_occurrences = EMBEDDINGS_DIR / 'combined_occurrences_test.pkl'
    
#     try:
#         with open(out_path_embeddings, 'wb') as f:
#             pickle.dump(combined_embeddings, f)

#         log.info(f"Written combined embeddings of length {len(combined_embeddings)} to {out_path_embeddings}")
#     except Exception as e:
#         print(f"An error occurred: {e}")

#     try:
#         with open(out_path_occurrences, 'wb') as f:
#             pickle.dump(combined_occurrences, f)

#         log.info(f"Written combined occurrences of length {len(combined_occurrences)} to {out_path_occurrences}")
#     except Exception as e:
#         print(f"An error occurred: {e}")

#     return combined_embeddings, combined_occurrences

# def main():
#     log.info("=" * 70)
#     log.info("  CONTEXTUALISED EMBEDDINGS")
#     log.info("=" * 70)
#     df = get_df()
#     wordlist = get_wordlist()
#     embeddings, occurrences = embed_corpus(df=df, target_words = None, out_dir = EMBEDDINGS_DIR)

#     combined_embeddings, combined_occurrences = combine(embeddings, occurrences, wordlist)

# if __name__ == "__main__":
#     main()

"""
Contextualised embeddings of the corpus with ECCO-BERT: embed every word of the
passages (or only the words in a target list), store the embedding of each
occurrence together with its passage, document and date, and merge singular
and plural forms of the words in a word list.

Run as a script to embed the passages from get_df() (cached as pickles) and
write the combined embeddings and occurrences.
"""
from transformers import AutoTokenizer, AutoModel
import torch
from collections import defaultdict
import time
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from huggingface_hub import login
import os, pickle
from dotenv import load_dotenv

from utils import log
from config import GLOBAL_COUNTS_PATH, EMBEDDINGS_DIR, RAW_PATH, FINAL_PATH
from data_import import get_df
from utils import read_and_parse

# Log in to Hugging Face with the token from the .env file
load_dotenv()  # reads .env from the current directory (or parents)

token = os.getenv("LOGIN_TOKEN")
if token is None:
    raise RuntimeError("LOGIN_TOKEN is not set")
login(token=token)
MODEL_NAME = 'TurkuNLP/eccobert-base-cased-v1'

log.info("Setup OK")


def get_wordlist(csv_path: Union[str, Path] = GLOBAL_COUNTS_PATH, min_freq: int = 10) -> List[str]:
    """
    Read the global word counts CSV (columns 'item' and 'count'), drop the
    item 'iii' and return the items with a count of at least min_freq.
    """
    df_counts = pd.read_csv(csv_path)
    df_counts = df_counts[df_counts['item'] != 'iii']
    wordlist = get_words_min_freq(df_counts, min_freq)
    log.info(f"Loaded word list from {csv_path}")
    return wordlist

def is_match(word: str, term_list: Optional[List[str]]) -> Union[str, bool]:
    """
    Check whether `word` is in term_list, directly or through its singular
    form (trailing 'ies' becomes 'y', otherwise a trailing 's' is removed).
    Returns `word` itself on a match and False
    otherwise.
    """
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

def get_words_min_freq(df: pd.DataFrame, freq: int) -> List[str]:
    """Return the entries of df['item'] whose df['count'] is at least `freq`."""
    return list(df[df["count"] >= freq]["item"])

def get_full_vector(pos: int, tokens: List[str]) -> Tuple[List[int], str]:
    """
    Starting at position `pos` in a list of word pieces, collect the following
    pieces that begin with '##' and join them to the piece at `pos`.
    Returns (indices, word): the positions of all pieces of the word and the
    reconstructed word.
    """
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

def get_match(word: str, term_list: Optional[List[str]]) -> Optional[str]:
    """
    Map `word` to its entry in term_list: `word` itself if it is in term_list
    (or term_list is empty), its singular form (trailing 'ies' becomes 'y',
    otherwise a trailing 's' is removed) if that is in term_list, and None
    otherwise.
    """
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


def embed_corpus(
    df: pd.DataFrame,
    target_words: Optional[List[str]] = None,
    model_name: str = MODEL_NAME,
    layer: int = -2,
    out_dir: Path = EMBEDDINGS_DIR,
) -> Tuple[Dict[str, List[np.ndarray]], Dict[str, List[tuple]]]:
    """
    Embed the occurrences of target_words in the passages of df.

    If embeddings.pkl and occurrences.pkl exist in out_dir, they are loaded
    and returned (an error while reading them leads to recomputation).
    Otherwise each passage in df['text'] is tokenised (truncated to 512
    tokens) and passed through the model, word pieces are joined into words
    (get_full_vector), lowercased and matched against target_words (is_match).
    For every match, the embedding of the word's first word piece from hidden
    layer `layer` is stored under the matched word together with its
    occurrence. The occurrences are extended with the doc_id and imprint_date
    of the passage (looked up in df), and both dictionaries are written to
    out_dir as pickle files.

    Args:
        df:           DataFrame with the columns 'text', 'doc_id' and
                      'imprint_date', one row per passage.
        target_words: Words to collect embeddings for (passed to is_match).
        model_name:   Hugging Face model identifier.
        layer:        Index of the hidden-state layer to extract
                      (-1 = last, -2 = second to last, ...).
        out_dir:      Directory of the pickle files.

    Returns:
        (embeddings, occurrences): embeddings[word] is a list of vectors;
        occurrences[word] is a parallel list of
        (passage_id, token_id, doc_id, date) tuples, where passage_id is the
        running index of the passage in df['text'] and token_id the position
        of the word's first word piece in the passage.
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
                
                
                layer_embeddings = torch.stack(hidden_states[-4:]).mean(dim=0)
                #layer_embeddings = hidden_states[layer]
                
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

def combine(
    embeddings: Dict[str, List[np.ndarray]],
    occurrences: Dict[str, List[tuple]],
    wordlist: List[str],
) -> Tuple[Dict[str, List[np.ndarray]], Dict[str, List[tuple]]]:
    """
    Merge the embeddings and occurrences of singular and plural forms: each
    word's entries are stored under the key returned by get_match(word,
    wordlist), so a plural and its singular end up together. Writes the result
    to combined_embeddings_test.pkl and combined_occurrences_test.pkl in
    EMBEDDINGS_DIR and returns both dictionaries.
    """
    log.info("Combining singular and plural tokens")
    combined_embeddings = defaultdict(list)
    for word, tokens in embeddings.items():
        match = get_match(word, wordlist)
        combined_embeddings[match].extend(tokens)

    combined_occurrences = defaultdict(list)
    for word, tokens in occurrences.items():
        match = get_match(word, wordlist)
        combined_occurrences[match].extend(tokens)

    
    out_path_embeddings = EMBEDDINGS_DIR / 'combined_embeddings_test.pkl'
    out_path_occurrences = EMBEDDINGS_DIR / 'combined_occurrences_test.pkl'
    
    try:
        with open(out_path_embeddings, 'wb') as f:
            pickle.dump(combined_embeddings, f)

        log.info(f"Written combined embeddings of length {len(combined_embeddings)} to {out_path_embeddings}")
    except Exception as e:
        print(f"An error occurred: {e}")

    try:
        with open(out_path_occurrences, 'wb') as f:
            pickle.dump(combined_occurrences, f)

        log.info(f"Written combined occurrences of length {len(combined_occurrences)} to {out_path_occurrences}")
    except Exception as e:
        print(f"An error occurred: {e}")

    return combined_embeddings, combined_occurrences

def main() -> None:
    """
    Load the passages (get_df) and the word list, embed all words of the
    passages (or load the cached embeddings) and merge singular and plural
    forms of the words in the word list.
    """
    log.info("=" * 70)
    log.info("  CONTEXTUALISED EMBEDDINGS")
    log.info("=" * 70)
    df = get_df()
    wordlist = get_wordlist()
    embeddings, occurrences = embed_corpus(df=df, target_words = None, out_dir = EMBEDDINGS_DIR)

    combined_embeddings, combined_occurrences = combine(embeddings, occurrences, wordlist)

if __name__ == "__main__":
    main()