# build_index.py
from datasets import Dataset
from sentence_transformers import SentenceTransformer
from transformers import RagRetriever
import faiss
from pathlib import Path
import numpy as np
import torch
import os

# Force CPU
# device = torch.device("cpu")
device = "mps" if torch.backends.mps.is_available() else "cpu" 


passages_path = Path("../data/docs/rag_passages.txt")
dataset_path = "../data/docs/rag_dataset"
index_path = "../data/docs/faiss_index.idx"

data_path = "../data/docs"
passages_file = os.path.join(data_path, "passages.npy")
faiss_index_file = os.path.join(data_path, "faiss_index.idx")

# retriever = RagRetriever.from_pretrained(
#     "facebook/rag-sequence-base",
#     index_name="custom",
#     passages_path=dataset_path,
#     index_path="../data/docs/faiss_index.idx",

# print(f"FAISS index built and saved to {index_path}")

# print("FAISS index built and saved to ../data/docs/faiss_index.idx")

# Load passages

with open(passages_path, "r", encoding="utf-8") as f:
    passages = [line.strip() for line in f if line.strip()]
np.save("../data/docs/passages.npy", passages)
print(f"passages.npy created with {len(passages)} passages.")

    
print(f"Loaded {len(passages)} passages.")

titles = [f"passage {i+1}" for i in range(len(passages))]

# Create embeddings
model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', device=device)
# model = SentenceTransformer('facebook/dpr-question_encoder-single-nq-base', device=device)
# embeddings = model.encode(passages, convert_to_numpy=True, device=device)
embeddings = model.encode(passages, convert_to_numpy=True, device=device)

# Normalize embeddings
embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

embeddings_list = [emb.tolist() for emb in embeddings]

print("Embeddings shape:", embeddings.shape)  # Should be (num_passages, 768)


dataset = Dataset.from_dict({
    "title": titles,
    "text": passages,
    "embeddings": [emb.tolist() for emb in embeddings]
})

dataset.save_to_disk("../data/docs/rag_dataset")
print("Dataset with embeddings saved to ../data/docs/rag_dataset")

# Build FAISS index (CPU)
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)
print(f"FAISS index built with {index.ntotal} vectors.")

# Save index
faiss.write_index(index, index_path)
print(f"FAISS index built! {len(passages)} passages indexed.")
