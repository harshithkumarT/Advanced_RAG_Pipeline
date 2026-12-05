# import the crossencoder model
from sentence_transformers import CrossEncoder

#define the pretrained reranking model
MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

#load the model on CPU
reranker = CrossEncoder(
    MODEL_NAME,
    device="cpu"
)

print("Reranking model loaded successfully.")

def prepare_document_pairs(question, retrieved_documents):
    #create a list to store question-doucment pairs
    pairs = []

    #Process every document returned by Hybrid Search
    for document, original_score in retrieved_documents:

        #Combine the user's question with the document content
        pair = (question, document.page_content)

        #add the pair to our list
        pairs.append(pair)

    #return all prepared pairs
    return pairs

def calculate_relevance_scores(pairs):
    #Send all question-document pairs to the cross-Enconder
    scores = reranker.predict(pairs)

    #return the relevance scores
    return scores


def combine_documents_with_scores(retrieved_documents, scores):
    #Combine each original document with its new relevance score
    scored_documents = [
        (document, float(score))
        for (document, original_score), score
        in zip(retrieved_documents, scores)
    ]
    # return documents with their cross -encoder scores
    return scored_documents

def sort_documents_by_relevance(scored_documents, top_k=3):

    # Sort documents by cross-Encoder score in descending order
    sorted_documents = sorted(
        scored_documents,
        key= lambda item: item[1],
        reverse=True
    )

    return sorted_documents[:top_k]

if __name__ == "__main__":

    # Import our existing Hybrid Search function
    from app.hybrid_retrieval import hybrid_search

    # Define a test question
    question = "What is the API endpoint for submitting leave requests?"

    # Retrieve five candidate documents
    retrieved_documents = hybrid_search(question, k=5)

    # Prepare question-document pairs
    pairs = prepare_document_pairs(question, retrieved_documents)

    # Display the prepared pairs
    print("\nTotal question-document pairs:", len(pairs))

    for index, pair in enumerate(pairs, start=1):
        print(f"\nPair {index}")
        print("Question:", pair[0])
        print("Document:", pair[1][:200])


        # Calculate relevance scores for all document pairs
    scores = calculate_relevance_scores(pairs)


    # Display the relevance scores
    print("\nCROSS-ENCODER RELEVANCE SCORES:")

    for index, score in enumerate(scores, start=1):
        print(f"Pair {index}: {float(score):.4f}")

        # Combine documents with their Cross-Encoder scores
    scored_documents = combine_documents_with_scores(
        retrieved_documents,
        scores
    )

    # Sort documents and retain the top three
    reranked_results = sort_documents_by_relevance(
        scored_documents,
        top_k=3
    )

    # Display the final reranked documents
    print("\nFINAL RERANKED DOCUMENTS:")

    for index, (document, score) in enumerate(reranked_results, start=1):
        print("\n" + "=" * 50)
        print("Rank:", index)
        print("Relevance Score:", round(score, 4))
        print("Section:", document.metadata.get("section_heading"))
        print("Content:", document.page_content)