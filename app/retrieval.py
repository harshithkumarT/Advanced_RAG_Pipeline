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
embeddings = HuggingFaceEmbeddings(
    model_name=MODEL_NAME,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)



# ==========================================
# STEP 3: CONNECT TO EXISTING CHROMADB
# ==========================================

client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)

vector_store = Chroma(
    client=client,
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings
)


# ==========================================
# STEP 4: SEMANTIC SEARCH FUNCTION
# ==========================================
def search_documents(question, k=3, category= None, threshold=1.0):
    metadata_filter = None
    if category:
        metadata_filter = {
            "category": category
        }
    results = vector_store.similarity_search_with_score(
        query=question,
        k=k,
        filter=metadata_filter,
        )

    # Filter results using the similarity distance threshold
    filtered_results = []

    for document, score in results:
        if score <= threshold:
            filtered_results.append((document, score))

    return filtered_results


#searching the documents using MMR method
def search_documents_mmr(
    question,
    k=3,
    fetch_k=10,
    category=None,
    lambda_mult= 0.5
):

    #Prepare metdata_filter
    metadata_filter = None

    #Restrict retrieval to a specific document category if provided
    if category:
        metadata_filter = {
            'category':category
        }

    #Perform Maximum Marginal Relevance retrieval
    results = vector_store.max_marginal_relevance_search(
        query=question,      #User's question
        k = k,                  #Number of final documents to return
        fetch_k=fetch_k,            #Number of candidate documents to consider
        lambda_mult=lambda_mult,            # Balance relevance and diversity
        filter = metadata_filter            # Apply metadata filtering
    )

    return results
