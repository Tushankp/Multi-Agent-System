# document_processor.py
import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredMarkdownLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_documents(file_paths: List[str]):
    """Load multiple documents of various formats."""
    docs = []
    for path in file_paths:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".pdf":
            loader = PyPDFLoader(path)
        elif ext == ".txt":
            loader = TextLoader(path, encoding="utf-8")
        elif ext == ".md":
            loader = UnstructuredMarkdownLoader(path)
        else:
            print(f"Skipping unsupported file: {path}")
            continue
        docs.extend(loader.load())
    return docs

def split_documents(documents, chunk_size=1000, chunk_overlap=200):
    """Split documents into overlapping chunks for better context."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
        length_function=len,
    )
    return text_splitter.split_documents(documents)