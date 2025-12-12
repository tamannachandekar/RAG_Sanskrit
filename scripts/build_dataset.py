# File: build_dataset.py
from datasets import Dataset
from pathlib import Path

# Load passages
passages_path = Path("../data/docs/rag_passages.txt")
with open(passages_path, "r", encoding="utf-8") as f:
    passages = f.read().splitlines()

# Create HuggingFace Dataset
dataset = Dataset.from_dict({"text": passages})


# Save Dataset to disk
dataset.save_to_disk("../data/docs/rag_dataset")
print("Dataset saved to ../data/docs/rag_dataset")