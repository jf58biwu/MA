"""
Compute sentence embeddings from paragraphs using Sentence Transformer model all-MiniLM-L6-v2 (n=384).
Sentence embeddings are used for Corpus Explorer visualization but not for analysis.
BERTopic and Semantic Search are experimented with but not used for thesis.
"""

import pickle
import pandas as pd
import re
import numpy as np

from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from umap import UMAP
from hdbscan import HDBSCAN

from config import OUT_DIR, EMBEDDINGS_DIR
from data_import import get_df
from utils import get_time_bin, log

EMBEDDING_MODEL = SentenceTransformer('all-MiniLM-L6-v2')

def search_txt_for_term(text, term):
    """
    Search raw text for single search term and exclude terms
    Args:
        context_size (int): Number of words before and after the matched word
    """
    if not text:
        return None
    #text = clean_text(text)

    pattern = r'\b' + re.escape(term) + r'\b'
    #pattern = re.escape(term)
    matches = re.findall(pattern, text, re.IGNORECASE)
    if matches == []:
        return None
    else:
        return matches[0]
    
def get_num_words(string):
    return len(string.split())
    
def search_df_for_terms(df, concept_list: list, min_length: int):
    results = []
    print(f"Processing data frame of length {len(df)}")

    for term in concept_list:
        
        try:
            temp_df = df.copy()
            temp_df['match'] = temp_df['text'].apply(
                lambda x: search_txt_for_term(x, term))
            temp_df = temp_df.dropna(subset=['match'])
            temp_df['excerpt_length'] = temp_df["text"].apply(get_num_words)
            
            results.append(temp_df)
        except Exception as e:
            print(f"Exception: {e}")
    results = pd.concat(results, ignore_index=True)
    results = results[results['num_tokens'] >= min_length]
    agg_dict = {col: 'first' for col in results.columns if col not in ['text', 'match']}
    agg_dict['match'] = list
    final_df = results.groupby('text', as_index=False).agg(agg_dict)
    print(f"{len(final_df)} results")
    return final_df

def make_sentence_embeddings(df, wordlist, wordlist_name):
    out_path = EMBEDDINGS_DIR / f"sentence_embeddings_{wordlist_name}.pkl"
    df_keywords = search_df_for_terms(df, wordlist, 20)
    keyword_texts = list(df_keywords["text"])
    try:
        with open(out_path, "rb") as f:
            embeddings = pickle.load(f)
    except Exception as e:
        log.info("No sentence embeddings found")
        embeddings = EMBEDDING_MODEL.encode(keyword_texts, show_progress_bar=True)
        log.info(f"Created {len(embeddings)} embeddings")
        with open(out_path, "wb") as f:
            pickle.dump(embeddings, f)
        log.info(f"Written sentence embeddings to {out_path}")
        
    log.info(f"Embeddings length: {len(embeddings)}")
    log.info(f"Keywords length: {len(keyword_texts)}")
    log.info(f"DF length: {len(df_keywords)}")
    return df_keywords, keyword_texts, embeddings

def embed_all_sentences(df):
    out_path = EMBEDDINGS_DIR / f"sentence_embeddings_all.pkl"
    
    texts = list(df["text"])
    try:
        with open(out_path, "rb") as f:
            embeddings = pickle.load(f)
    except Exception as e:
        log.info("No sentence embeddings found")
        embeddings = EMBEDDING_MODEL.encode(texts, show_progress_bar=True)
        log.info(f"Created {len(embeddings)} embeddings")
        with open(out_path, "wb") as f:
            pickle.dump(embeddings, f)
        log.info(f"Written sentence embeddings to {out_path}")
        
    log.info(f"Embeddings length: {len(embeddings)}")
    log.info(f"Keywords length: {len(texts)}")
    log.info(f"DF length: {len(df)}")
    return embeddings

def run_bertopic(texts, embeddings, min_cluster_size=10, umap_n_components=10):

    umap_model = UMAP(n_neighbors=15, n_components=umap_n_components, metric='euclidean', low_memory=False)

    hdbscan_model = HDBSCAN(min_cluster_size=min_cluster_size, metric='euclidean', prediction_data=True)

    vectorizer_model = CountVectorizer(stop_words="english", min_df=2, ngram_range=(1, 2))

    topic_model = BERTopic(
            umap_model=umap_model,
            hdbscan_model=hdbscan_model,
            vectorizer_model=vectorizer_model,
        )

    # Fit
    topics, probs = topic_model.fit_transform(texts, embeddings)

    # Visualize
    reduced_embeddings = UMAP(n_neighbors=10, n_components=2, min_dist=0.0, metric='cosine').fit_transform(embeddings)
    topic_model.visualize_documents(texts, reduced_embeddings=reduced_embeddings)
    topic_info = pd.DataFrame(topic_model.get_topic_info())
    print(topic_info)
    topic_info.to_csv(OUT_DIR / "topic_info_keywords.csv")

    try:
        fig = topic_model.visualize_document_datamap(texts, reduced_embeddings=reduced_embeddings, interactive=True)
        out_path = OUT_DIR / "topic_model_keywords.html"
        fig.save(out_path)
    except Exception as e:
        print(f"An error occurred during visualization: {e}")

    return topic_model

def get_cluster_distribution_bertopic(df, labels, strategy):
    """
    Compute cluster distribution per time bin for BERTopic labels.
    Analogous to cluster_distribution() for contextualised embeddings.

    Parameters:
        df:       DataFrame with column 'date', aligned with labels
        labels:   list/array of topic labels aligned with df rows (-1 = outlier)
        strategy: binning strategy string e.g. '20y'

    Returns:
        distributions: DataFrame (frame x cluster), normalized rows
    """
    labels = np.array(labels)
    frames = np.array([get_time_bin(d, strategy) for d in df['date']])

    tmp = pd.DataFrame({'frame': frames, 'label': labels})
    tmp = tmp[tmp['label'] != -1]  # drop outliers

    pivot = tmp.pivot_table(index='frame', columns='label',
                            aggfunc='size', fill_value=0)
    distributions = pivot.div(pivot.sum(axis=1), axis=0)
    return distributions


def semantic_search(query, embeddings, texts, df, embedding_model, top_n=10):
    """
    Parameters:
        query:          string — target sentence to search for
        doc_embeddings: np.array of shape (n_docs, 384)  # MiniLM is 384-dim
        docs:           list of strings corresponding to each embedding
        embedding_model: loaded SentenceTransformer model
        top_n:          number of results to return
    """
    query_embedding = embedding_model.encode([query])  # shape (1, 384)

    sims = cosine_similarity(query_embedding, embeddings)[0]
    top_indices = np.argsort(sims)[::-1][:top_n]
    print(top_indices)

    results = [(i, query, texts[i], df.iloc[i]["text"], df.iloc[i]["imprint_date"],  df.iloc[i]["title"], float(sims[i])) for i in top_indices]
    
    result_df = pd.DataFrame(results, columns=["index", "query_text", "similar_text", "check", "imprint_date", "title","similarity"])
    result_df.to_csv(OUT_DIR / "similar_sentences.csv")

    #print_similarity_results(query, results)

    return result_df


def print_similarity_results(query, results):
    print(f"Query: {query}")
    for i, query_, text, text2, year, score in results:
        print(f"({i}) Score: {score:.8f} | {text[:100]} | {year}")




def main():
    df = get_df()
    sentence_embeddings = embed_all_sentences(df)
    #run_bertopic(keyword_texts, embeddings)
    #query = "A periodical looseness ought never to be stopped. It is always an effort of nature to carry off some offending matter, which, if retained in the body, might have fatal effects."
    #results = semantic_search(query, sentence_embeddings, list(df["text"]), df, EMBEDDING_MODEL, 10)
    
if __name__ == "__main__":
    main()