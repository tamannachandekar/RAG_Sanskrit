from ingest import load_documents
from scripts.preprocess import preprocess_documents
from embed import load_embedding_model, embed_chunks
from retrieve import create_faiss_index, retrieve_top_k
from generate import load_llm, generate_answer

import numpy as np

# STEP 1: Load and preprocess documents
print("Loading documents...")
docs = load_documents()

print("Preprocessing...")
chunks = preprocess_documents(docs)

# STEP 2: Embedding
print("Embedding chunks...")
embed_model = load_embedding_model()
embeddings = embed_chunks(embed_model, chunks)

# STEP 3: Create FAISS index
print("Creating FAISS index...")
index = create_faiss_index(np.array(embeddings))

# STEP 4: Load LLM
print("Loading LLM...")
llm = load_llm()

# MAIN LOOP
print("\n=== Sanskrit RAG System Ready ===\n")

while True:
    query = input("Enter Sanskrit query (or 'exit'): ")
    if query.lower() == "exit":
        break

    q_emb = embed_chunks(embed_model, [query])
    top_ids = retrieve_top_k(np.array(q_emb), index, k=3)

    context = " ".join([chunks[i] for i in top_ids])

    answer = generate_answer(context, query, llm)
    print("\n🔹 Answer:", answer, "\n")



# from flask import Flask, request, jsonify
# from generate import generate_response

# app = Flask(__name__)

# @app.route('/query', methods=['POST'])
# def query():
#     data = request.get_json()
#     query = data.get('query', '')
#     if not query:
#         return jsonify({'error': 'Query is required'}), 400
#     response = generate_response(query)
#     return jsonify({'response': response})

# if __name__ == '__main__':
#     app.run(debug=True)
