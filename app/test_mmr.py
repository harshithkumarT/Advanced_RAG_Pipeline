
# Import our MMR retrieval function
from app.retrieval import search_documents_mmr

# Define a question that may retrieve multiple related sections
question = "What leave benefits do employees receive?"

print("\nUSER QUESTION")
print(question)

# Retrieve documents using MMR
results = search_documents_mmr(
    question=question,
    k=3,                            # Return 3 final chunks
    fetch_k=10,                     # Consider up to 10 candidate chunks
    category=None,                  # Search across all document categories
    lambda_mult=0.8                 # Balance relevance and diversity
)

print("\nMMR RETRIEVED DOCUMENTS:")

# Handle the case where no documents are returned
if not results:
    print("No documents found.")

else:
    # Display each selected document and its metadata
    for index, document in enumerate(results, start=1):

        print("\n" + "=" * 50)
        print(f"Result: {index}")

        print("\nContent:")
        print(document.page_content)

        print("\nMetadata:")
        print(document.metadata)
