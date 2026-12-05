# Import our BM25 retrieval function
from app.bm25_retrieval import search_documents_bm25


# Define a question containing technical keywords
question = "What is the API endpoint for submitting leave requests?"

print("\nUSER QUESTION:")
print(question)


# Search the document collection using BM25
results = search_documents_bm25(
    question=question,
    k=3
)


print("\nBM25 RETRIEVED DOCUMENTS:")

# Handle the case where no matching documents are found
if not results:
    print("No relevant documents found.")

else:
    # Display the retrieved documents and their BM25 scores
    for index, (document, score) in enumerate(results, start=1):

        print("\n" + "=" * 50)
        print(f"Result: {index}")

        print("BM25 Score:", round(score, 4))

        print("\nContent:")
        print(document.page_content)

        print("\nMetadata:")
        print(document.metadata)