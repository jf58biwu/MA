from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np

# Import your existing pipeline
from sentence_embeddings import semantic_search, EMBEDDING_MODEL   # your existing function
from data_import import df_paragraphs, df_texts, sentence_embeddings          # your existing data module

app = Flask(__name__)
CORS(app)  # allow requests from the local HTML file

@app.route('/search', methods=['GET'])
def search():
    query   = request.args.get('q', '')
    top_n   = int(request.args.get('n', 20))

    if not query:
        return jsonify([])

    top_indices, sims = semantic_search(
        query=query,
        embeddings=sentence_embeddings,
        texts=list(df_paragraphs['passage_text']),
        df = df_paragraphs,
        embedding_model=EMBEDDING_MODEL,
        top_n=top_n
    )

    # Return passage_ids and scores so the JS can highlight them
    results = [
        {'passage_id': int(df_paragraphs.iloc[i]['passage_id']), 'score': float(sims[j])}
        for j, i in enumerate(top_indices)
    ]
    return jsonify(results)

if __name__ == '__main__':
    app.run(port=5000, debug=False)