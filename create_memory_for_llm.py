import os
import sys

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

DATA_PATH = "data/"
DB_FAISS_PATH = "vectorstore/db_faiss"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# Step 1: Load raw PDF(s)
def load_pdf_files(data):
    loader = DirectoryLoader(data, glob="*.pdf", loader_cls=PyPDFLoader)
    return loader.load()


# Step 2: Create Chunks
def create_chunks(extracted_data):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return text_splitter.split_documents(extracted_data)


# Step 3: Embedding model
def get_embedding_model():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def main():
    if not os.path.isdir(DATA_PATH) or not any(f.lower().endswith(".pdf") for f in os.listdir(DATA_PATH)):
        sys.exit(f"'{DATA_PATH}' folder mein koi PDF nahi mili. Apni PDF wahan rakhein.")

    documents = load_pdf_files(DATA_PATH)
    print("Length of PDF pages:", len(documents))

    text_chunks = create_chunks(documents)
    print("Length of text chunks:", len(text_chunks))

    # Step 4: Store embeddings in FAISS
    db = FAISS.from_documents(text_chunks, get_embedding_model())
    os.makedirs(DB_FAISS_PATH, exist_ok=True)
    db.save_local(DB_FAISS_PATH)
    print("Vector store saved at", DB_FAISS_PATH)


if __name__ == "__main__":
    main()
