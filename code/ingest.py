import os
import pdfplumber

def load_documents(path="data/docs"):
    documents = []
    
    for file in os.listdir(path):
        file_path = os.path.join(path, file)

        # Load TXT
        if file.endswith(".txt"):
            with open(file_path, 'r', encoding='utf-8') as f:
                documents.append(f.read())

        # Load PDF
        elif file.endswith(".pdf"):
            text = ""
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    text += page.extract_text() + "\n"
            documents.append(text)

    return documents

if __name__ == "__main__":
    docs = load_documents()
    print("Loaded", len(docs), "documents")


# import os
# import pdfplumber
# from pypdf2 import PdfReader
# from langchain.document_loaders import TextLoader
# from langchain.schema import Document

# def load_pdf_with_pdfplumber(file_path):
#     """Load PDF using pdfplumber."""
#     with pdfplumber.open(file_path) as pdf:
#         text = ""
#         for page in pdf.pages:
#             text += page.extract_text() + "\n"
#     return text

# def load_pdf_with_pypdf2(file_path):
#     """Load PDF using PyPDF2."""
#     reader = PdfReader(file_path)
#     text = ""
#     for page in reader.pages:
#         text += page.extract_text() + "\n"
#     return text

# def load_documents(data_dir="data/docs"):
#     """Load all documents from the data/docs directory."""
#     documents = []
#     for filename in os.listdir(data_dir):
#         file_path = os.path.join(data_dir, filename)
#         if filename.endswith(".pdf"):
#             try:
#                 text = load_pdf_with_pdfplumber(file_path)
#             except:
#                 text = load_pdf_with_pypdf2(file_path)
#             documents.append(Document(page_content=text, metadata={"source": filename}))
#         elif filename.endswith(".txt"):
#             loader = TextLoader(file_path)
#             documents.extend(loader.load())
#     return documents

# if __name__ == "__main__":
#     docs = load_documents()
#     print(f"Loaded {len(docs)} documents.")
