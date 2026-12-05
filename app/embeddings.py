
from pathlib import Path

import chromadb

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# ==========================================
# STEP 1: CONFIGURATION
# ==========================================

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHROMA_DIR = Path("chroma_db")

COLLECTION_NAME = "technova_documents"


# ==========================================
# STEP 2: LOAD EMBEDDING MODEL
# ==========================================

def create_embedding_model():

    embeddings = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,

        model_kwargs={
            "device": "cpu"
        },

        encode_kwargs={
            "normalize_embeddings": True
        }
    )

    return embeddings


# ==========================================
# STEP 3: STORE CHUNKS IN CHROMADB
# ==========================================

def save_chunks_to_chroma(chunks):

    print("\nLoading embedding model...")

    embeddings = create_embedding_model()

    print("Embedding model loaded successfully.")

    # Create persistent ChromaDB client
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    # Remove the previous collection before rebuilding it.
    # This prevents duplicate chunks when ingestion is rerun.
    existing_collections = {
        collection.name
        for collection in client.list_collections()
    }

    if COLLECTION_NAME in existing_collections:
        client.delete_collection(COLLECTION_NAME)

    print("\nConverting chunks into embeddings...")

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        client=client
    )

    print("\nSuccessfully stored documents in ChromaDB.")

    print("Total chunks stored:", len(chunks))

    return vector_store
