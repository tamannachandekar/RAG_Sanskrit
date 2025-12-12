import faiss
import numpy as np

def create_faiss_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))
    return index

def retrieve_top_k(query_embedding, index, k=3):
    D, I = index.search(query_embedding, k)
    return I[0]

if __name__ == "__main__":
    emb = np.random.random((10, 384)).astype('float32')
    index = create_faiss_index(emb)
    q = np.random.random((1, 384)).astype('float32')
    print(retrieve_top_k(q, index))




# from embed import load_vectorstore

# def retrieve_documents(query, k=5):
#     """Retrieve relevant documents based on query."""
#     vectorstore = load_vectorstore()
#     docs = vectorstore.similarity_search(query, k=k)
#     return docs

# if __name__ == "__main__":
#     query = "What is Sanskrit?"
#     docs = retrieve_documents(query)
#     print(f"Retrieved {len(docs)} documents for query: {query}")
