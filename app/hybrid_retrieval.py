# Import BM25 keyword-based retrieval
from app.bm25_retrieval import search_documents_bm25

# Import existing semantic vector retrieval
from app.retrieval import search_documents

# Confirm that both retrieval methods are available
print("BM25 retrieval imported successfully.")
print("Vector retrieval imported successfully.")


def hybrid_search(question, k=3, fetch_k=10, category=None):
    #step 1: get keyword-based results form BM25
    bm25_results = search_documents_bm25(question=question, k= fetch_k)

    #step 2: Get semantic results from vector search
    vector_results = search_documents(question=question, k = fetch_k, category = category, threshold= float("inf"))

    # step 3: Stored the combined RRF scores
    fused_scores = {}

    #step 4: Process both retrieval results lists
    retrieval_lists = [bm25_results, vector_results]

    for results in retrieval_lists:
        #Rank starts at 1 because RRf uses 1-based ranking

        for rank, (document, original_score) in enumerate(results, start=1):

            #create a stable  key to identify the same document
            document_key = (
                document.metadata.get('source'),
                document.metadata.get("page"),
                document.metadata.get("section_heading"),
                document.page_content
            )

            #Add this document's reciprocal rank contribution
            if document_key not in fused_scores:
                fused_scores[document_key] = {
                    "document": document,
                    "score":0.0
                }

            fused_scores[document_key]["score"] +=1 /(60 + rank)

    #step 5: Sort documents by combined RRF scorer (highest first)
    ranked_results = sorted(
        fused_scores.values(),
        key = lambda item: item["score"],
        reverse=True
    )

    # step 6: Return only the top k documents
    return[
        (item["document"], item["score"])
        for item in ranked_results[:k]
    ]


if __name__ == "__main__":
    # Define a test question
    question = "What is the API endpoint for submitting leave requests?"

    # Run hybrid retrieval
    results = hybrid_search(question, k=3)

    # Display the combined results
    print("\nHYBRID SEARCH RESULTS:")

    for index, (document, score) in enumerate(results, start=1):
        print("\n" + "=" * 50)
        print("Result:", index)
        print("RRF Score:", round(score, 5))
        print("Content:")
        print(document.page_content)
        print("Metadata:")
        print(document.metadata)
    