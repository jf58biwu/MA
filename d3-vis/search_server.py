"""
Search Server
=============
Flask API for semantic search in the Corpus Explorer.

Two endpoints:

    GET /similar?passage_id=<int>&n=<int>
        Find passages similar to a passage already in the corpus.
        Looks up the pre-computed embedding by index — no re-embedding needed.

    GET /search?q=<str>&n=<int>
        Embed a free-text query string and find similar passages.
        Uses the same sentence transformer model as the pipeline.

Both return JSON:
    [{"passage_id": int, "score": float}, ...]
sorted by descending similarity score.

Usage:
    python search_server.py
    Server runs on http://localhost:50002
"""
import sys, os
from pathlib import Path

# Add src directory to path so imports work regardless of where you run from
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
# sys.path.append(os.path.abspath("src"))
# print(sys.path[-1])

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Import your existing pipeline
from sentence_embeddings import EMBEDDING_MODEL
from data_import import df_paragraphs, sentence_embeddings

app = Flask(__name__)
CORS(app)  # allow requests from the local HTML file

# ---------------------------------------------------------------------------
# Build a passage_id -> row index lookup once at startup
# ---------------------------------------------------------------------------

# Pre-normalise embeddings for fast cosine similarity
# Shape: (n_passages, embed_dim)
EMBEDDINGS_MATRIX = np.array(sentence_embeddings)
NORMS = np.linalg.norm(EMBEDDINGS_MATRIX, axis=1, keepdims=True)
EMBEDDINGS_NORM = EMBEDDINGS_MATRIX / np.where(NORMS == 0, 1, NORMS)


def find_similar(query_embedding: np.ndarray, top_n: int, exclude_idx: int = None):
    """
    Find the top_n passages most similar to query_embedding.

    Args:
        query_embedding:    1D numpy array of shape (embed_dim,).
        top_n:              Number of results to return.
        exclude_idx:        Row index to exclude from results
                            (used when querying by passage_id to
                            exclude the query passage itself).

    Returns:
        List of (passage_id, score) tuples sorted by descending score.
    """
    # Normalise query
    norm = np.linalg.norm(query_embedding)
    if norm > 0:
        query_norm = query_embedding / norm
    else:
        query_norm = query_embedding

    # Cosine similarities against all passages
    sims = EMBEDDINGS_NORM @ query_norm  # shape: (n_passages,)

    # Exclude the query passage itself if requested
    if exclude_idx is not None:
        sims[exclude_idx] = -1.0

    # Top-n indices sorted by descending similarity
    top_indices = np.argsort(sims)[::-1][:top_n]

    results = []
    for idx in top_indices:
        passage_id = int(idx)
        results.append({
            'passage_id': passage_id,
            'score':      float(sims[idx]),
        })

    return results


# ---------------------------------------------------------------------------
# Endpoint 1: find passages similar to a corpus passage
# ---------------------------------------------------------------------------

@app.route('/similar', methods=['GET'])
def similar():
    try:
        passage_id = int(request.args.get('passage_id', ''))
    except (ValueError, TypeError):
        return jsonify({'error': 'passage_id must be an integer'}), 400

    top_n = int(request.args.get('n', 20))

    if passage_id < 0 or passage_id >= len(EMBEDDINGS_MATRIX):
        return jsonify({'error': f'passage_id {passage_id} out of range'}), 404

    query_embedding = EMBEDDINGS_MATRIX[passage_id]
    results = find_similar(query_embedding, top_n, exclude_idx=passage_id)
    return jsonify(results)


# ---------------------------------------------------------------------------
# Endpoint 2: embed a free-text query and find similar passages
# ---------------------------------------------------------------------------

@app.route('/search', methods=['GET'])
def search():
    """
    GET /search?q=<str>&n=<int>

    Embed a free-text query string and find similar passages.

    Query params:
        q   (required) query string
        n   (optional) number of results, default 20
    """
    query = request.args.get('q', '').strip()
    top_n = int(request.args.get('n', 20))

    if not query:
        return jsonify([])

    # Embed the query string using the same model as the pipeline
    query_embedding = EMBEDDING_MODEL.encode(
        query,
        normalize_embeddings=False,
        show_progress_bar=False,
    )

    results = find_similar(query_embedding, top_n)
    return jsonify(results)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print(f"Loaded {len(df_paragraphs)} passages.")
    print(f"Embedding matrix: {EMBEDDINGS_MATRIX.shape}")
    print("Server running on http://localhost:5000")
    app.run(port=5000, debug=False)
