
import json
import os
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
import datamapplot

from utils import OUT_DIR, EMBEDDINGS_DIR
from utils import get_df, log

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

def run_bertopic(texts, embeddings):

    umap_model = UMAP(n_neighbors=15, n_components=10, metric='euclidean', low_memory=False)

    hdbscan_model = HDBSCAN(min_cluster_size=10, metric='euclidean', prediction_data=True)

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
        out_path = OUT_DIR / "topic_model_keywords.svg"
        fig.savefig(out_path)
    except Exception as e:
        print(f"An error occurred during visualization: {e}")

    return topic_model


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

    results = [(i, query, texts[i], df.iloc[i]["text"], df.iloc[i]["imprint_date"], float(sims[i])) for i in top_indices]
    
    pd.DataFrame(results, columns=["index", "query_text", "similar_text", "check", "imprint_date", "similarity"]).to_csv(OUT_DIR / "similar_sentences.csv")
    return results


def print_similarity_results(query, results):
    print(f"Query: {query}")
    for i, query_, text, text2, year, score in results:
        print(f"({i}) Score: {score:.8f} | {text[:100]} | {year}")




def main():
    df = get_df()
    wordlist, wordlist_name = ["body","bodies","bodily"], "body_words"
    df_keywords, keyword_texts, embeddings = make_sentence_embeddings(df, wordlist, wordlist_name)
    #run_bertopic(keyword_texts, embeddings)
    query = "A periodical looseness ought never to be stopped. It is always an effort of nature to carry off some offending matter, which, if retained in the body, might have fatal effects."
    results = semantic_search(query, embeddings, keyword_texts, df_keywords, EMBEDDING_MODEL, 10)
    print_similarity_results(query, results)


if __name__ == "__main__":
    main()