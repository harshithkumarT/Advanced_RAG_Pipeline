from pathlib import Path
import chromadb
import re
from langchain_core.documents import Document

# Import BM25Okapi to build our keyword-search index
from rank_bm25 import BM25Okapi

CHROMA_DIR=Path("chroma_db")

# Name of the existing ChromaDB collection
COLLECTION_NAME = "technova_documents"

# Connect to the existing persistent ChromaDB database
client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)

# Access the existing TechNova document collection
collection = client.get_collection(
    name=COLLECTION_NAME
)


#Retrieve document text and metadata from ChromaDB
stored_data = collection.get(
    include=["documents","metadatas"]
)

documents = [
    Document(
        page_content=content,
        metadata=metadata or {}
    )
    for content, metadata in zip(
        stored_data["documents"],
        stored_data["metadatas"]
    )
]



def tokenize_text(text):
    #convert all text to lowercase for consistent matching 
    text = text.lower()

    # Extract tokens while preserving technical characters
    raw_tokens = re.findall(r"[a-zA-Z0-9_./-]+", text)

    # Remove punctuation from token boundaries
    tokens = [
        token.strip(".,!?;:()[]{}\"'")
        for token in raw_tokens
    ]

    return tokens

# ==========================================
# STEP 4: TOKENIZE ALL DOCUMENT CHUNKS
# ==========================================

# Extract the text from every stored document and tokenize it
tokenized_documents = [
    tokenize_text(document)
    for document in stored_data['documents']
]


# ==========================================
# STEP 5: CREATE THE BM25 INDEX
# ==========================================

# Build a kew=yword-search index using all tokenized documents
bm25 = BM25Okapi(tokenized_documents)


# ==========================================
# STEP 6: SEARCH DOCUMENTS USING BM25
# ==========================================


def search_documents_bm25(question, k=3):

    # Step 1: Convert the user's question into tokens
    tokenized_question = tokenize_text(question)

    # Step 2: Calculate BM25 scores for all documents
    scores = bm25.get_scores(tokenized_question)

    # Step 3: Sort document indexes by score (highest first)
    ranked_indexes = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )

    # Step 4: Store the top matching documents
    results = []

    for index in ranked_indexes:

        # Get the corresponding document and its BM25 score
        document = documents[index]
        score = scores[index]

        # Ignore documents with no keyword match
        if score <= 0:
            continue

        # Store the document and its score
        results.append((document, float(score)))

        # Stop after collecting the requested number of results
        if len(results) == k:
            break

    return results





# Test our tokenizer with a technical example
sample_text = "API endpoint: POST /api/leave/request uses Node.js."

print("\nOriginal text:")
print(sample_text)

print("\nTokenized text:")
print(tokenize_text(sample_text))



if __name__ == "__main__":

    # Display the number of chunks in ChromaDB
    print("Total chunks in ChromaDB:", collection.count())

    # Display the number of documents retrieved
    print("Retrieved documents:", len(documents))

    # Test the tokenizer with a technical example
    sample_text = "API endpoint: POST /api/leave/request uses Node.js."

    print("\nOriginal text:")
    print(sample_text)

    print("\nTokenized text:")
    print(tokenize_text(sample_text))

    # Confirm that the BM25 index was created
    print("\nBM25 index created successfully.")