# File: run_rag.py
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import torch

# Device (MPS for Mac GPU, else CPU)
device = "mps" if torch.backends.mps.is_available() else "cpu"

# ------------------------------
# Load FAISS index and passages
# ------------------------------
# Correct paths
passages_path = "../data/docs/passages.npy"
faiss_index_path = "../data/docs/faiss_index.idx"

# Load passages
passages = np.load(passages_path, allow_pickle=True)

# Load FAISS index
index = faiss.read_index(faiss_index_path)

# ------------------------------
# Load embedding model
# ------------------------------
model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', device=device)

# ------------------------------
# Query function
# ------------------------------
# Query function
def query_rag(question, top_k=5):
    """
    Encode the query, search FAISS, return top_k passages
    """
    # Encode and normalize query
    q_emb = model.encode([question], convert_to_numpy=True, device=device)
    q_emb = q_emb / np.linalg.norm(q_emb, axis=1, keepdims=True)

    # FAISS search
    D, I = index.search(q_emb, top_k)
    results = [passages[i] for i in I[0]]
    
    results = [p[:100] + "..." if len(p) > 100 else p for p in results]

    print("Distances:", D)  # optional, smaller = more similar
    return results

# ------------------------------
# Main interactive loop
# ------------------------------
if __name__ == "__main__":
    query = input("Enter your Sanskrit query: ")
    top_passages = query_rag(query, top_k=3)

    print("\nTop passages retrieved:\n")
    for i, p in enumerate(top_passages, 1):
        print(f"{i}. {p}\n")



# # Paths
# dataset_path = "../data/docs/rag_dataset"      # HuggingFace Dataset folder
# index_path = "../data/docs/faiss_index.idx"    # FAISS index

# # Load retriever
# # retriever = RagRetriever.from_pretrained(
# #     "facebook/rag-sequence-base",
# #     index_name="custom",
# #     passages_path=dataset_path,
# #     index_path=index_path,
# # )

# # Load tokenizer and RAG model
# tokenizer = RagTokenizer.from_pretrained("facebook/rag-sequence-base")

# retriever = RagRetriever.from_pretrained(
#     "facebook/rag-sequence-base",
#     index_name="custom",
#     passages_path=dataset_path,
#     index_path=index_path
# )

# model = RagSequenceForGeneration.from_pretrained(
#     "facebook/rag-sequence-base",
#     retriever=retriever
# )

# # Interactive query input
# query = input("Enter your Sanskrit query: ")

# # Tokenize query
# inputs = tokenizer([query], return_tensors="pt")

# # Generate answer
# generated = model.generate(**inputs)

# # Decode and print
# answer = tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
# print("\nRAG Answer:\n", answer)



