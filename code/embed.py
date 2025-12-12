from sentence_transformers import SentenceTransformer

def load_embedding_model():
    model = SentenceTransformer("paraphrase-MiniLM-L6-v2")
    return model

def embed_chunks(model, chunks):
    embeddings = model.encode(chunks)
    return embeddings

if __name__ == "__main__":
    model = load_embedding_model()
    sample = ["अयं आत्मा ब्रह्म"]
    print(embed_chunks(model, sample))




# from sentence_transformers import SentenceTransformer
# from langchain.vectorstores import FAISS
# from langchain.embeddings import SentenceTransformerEmbeddings
# import pickle
# import os

# def create_embeddings(documents, model_name='sentence-transformers/all-MiniLM-L6-v2'):
#     """Create embeddings for documents."""
#     embedding_model = SentenceTransformerEmbeddings(model_name=model_name)
#     vectorstore = FAISS.from_documents(documents, embedding_model)
#     return vectorstore

# def save_vectorstore(vectorstore, path='data/processed/vectorstore.pkl'):
#     """Save vectorstore to disk."""
#     with open(path, 'wb') as f:
#         pickle.dump(vectorstore, f)

# def load_vectorstore(path='data/processed/vectorstore.pkl'):
#     """Load vectorstore from disk."""
#     with open(path, 'rb') as f:
#         return pickle.load(f)

# if __name__ == "__main__":
#     from preprocess import split_documents
#     from ingest import load_documents
#     docs = load_documents()
#     processed_docs = split_documents(docs)
#     vectorstore = create_embeddings(processed_docs)
#     save_vectorstore(vectorstore)
#     print("Embeddings created and saved.")
