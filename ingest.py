import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
import config

def build_vector_store():
    print("Loading documents from directory...")
    loader = PyPDFDirectoryLoader(config.DATA_DIRECTORY)
    docs = loader.load()

    if not docs:
        print(f"No documents found in {config.DATA_DIRECTORY}. Please add some PDFs.")
        return

    print("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)

    print("Generating embeddings and storing in ChromaDB...")
    embeddings = HuggingFaceEmbeddings(
        model="sentence-transformers/all-mpnet-base-v2"
        # google_api_key=config.GOOGLE_API_KEY
    )
    
    # Create and persist the vector store
    Chroma.from_documents(documents=splits, embedding=embeddings, persist_directory=config.VECTOR_DB_PATH)
    print("Vector store successfully built!")

if __name__ == "__main__":
    build_vector_store()