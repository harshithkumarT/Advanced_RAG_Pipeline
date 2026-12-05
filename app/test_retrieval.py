from app.retrieval import search_documents


# ==========================================
# TEST SEMANTIC SEARCH
# ==========================================
question = "What is the API endpoint for submitting leave requests?"
print("\nUSER QUESTION")

print(question)


# Retrieve the top 3 relevant chunks
results = search_documents(
    question,
    k=3,
    category=None,
    threshold=2.0  # Allow the top 3 results for comparison
)

print("\n RETRIEVED DOUCMENTS:")

if not results:
    print("No relevant documents found.")


for index, (document, score) in enumerate(results, start=1):
    print("\n" + "=" * 50)

    print(f"Result: {index}")

    print("Similarity distance:", round(score, 4))

    print("Content:")
    print(document.page_content)

    print("\nMetadata:")
    print(document.metadata)
