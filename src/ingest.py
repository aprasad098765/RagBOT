import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

def load_document(file_path_or_url):
    """Loads a document based on its extension or if it's a URL."""
    if file_path_or_url.startswith("http://") or file_path_or_url.startswith("https://"):
        loader = WebBaseLoader(file_path_or_url)
    elif file_path_or_url.endswith(".pdf"):
        loader = PyPDFLoader(file_path_or_url)
    elif file_path_or_url.endswith(".txt"):
        loader = TextLoader(file_path_or_url, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type or URL: {file_path_or_url}")
    
    return loader.load()

def chunk_documents(documents, chunk_size=1000, chunk_overlap=200):
    """Splits documents into smaller chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    return text_splitter.split_documents(documents)

def create_vector_store(chunks, persist_directory="faiss_index"):
    """Creates a FAISS vector store from document chunks and saves it locally."""
    # Initialize the Google Gemini Embedding model
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(persist_directory)
    print(f"Vector store saved to {persist_directory}")
    return vector_store

def ingest_source(source, persist_directory="faiss_index"):
    """End-to-end ingestion pipeline for a single source."""
    print(f"Loading {source}...")
    documents = load_document(source)
    
    if not documents:
        raise ValueError(f"No documents were loaded from {source}. Is the file or URL empty?")
        
    print(f"Chunking {len(documents)} document(s)...")
    chunks = chunk_documents(documents)
    
    if not chunks:
        raise ValueError(f"No text chunks could be extracted from {source}. The content might be empty or unreadable.")
        
    print(f"Creating and saving vector store with {len(chunks)} chunks...")
    create_vector_store(chunks, persist_directory)
    print("Ingestion complete!")

if __name__ == "__main__":
    # Example usage:
    # ingest_source("https://lilianweng.github.io/posts/2023-06-23-agent/")
    pass
