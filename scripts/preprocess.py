# preprocess.py
from indicnlp.tokenize.sentence_tokenize import sentence_split
from pathlib import Path
import sys
sys.path.append("/Users/tamy_08/Desktop/indic_nlp_resources")


def clean_text(text):
    text = text.replace("\n", " ")
    text = text.strip()
    return text

def chunk_text(text, chunk_size=250):
    words = text.split()
    chunks = [' '.join(words[i:i + chunk_size]) 
              for i in range(0, len(words), chunk_size)]
    return chunks

def preprocess_documents(docs):
    cleaned = [clean_text(doc) for doc in docs]
    all_chunks = []

    for doc in cleaned:
        chunks = chunk_text(doc)
        all_chunks.extend(chunks)

    return all_chunks

if __name__ == "__main__":
    # Load Sanskrit text
    doc_path = Path("../data/docs/rag_doc.txt")
    with open(doc_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    # Preprocess and chunk
    chunks = preprocess_documents([raw_text])

    # Save passages
    passages_path = Path("../data/docs/rag_passages.txt")
    with open(passages_path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk + "\n")

    print(f"Preprocessing done! {len(chunks)} passages saved to rag_passages.txt")