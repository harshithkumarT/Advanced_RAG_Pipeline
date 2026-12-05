
import os

from dotenv import load_dotenv
from google import genai


# ==========================================
# STEP 1: LOAD ENVIRONMENT VARIABLES
# ==========================================

# Read API keys and configuration from the .env file
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Use the model configured in .env
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


# ==========================================
# STEP 2: PREPARE CONTEXT WITH SOURCE LABELS
# ==========================================

def prepare_labeled_context(reranked_documents):

    # Store document text with its corresponding source label
    context_parts = []

    # Store readable source citations
    citations = []

    # Process each reranked document
    for index, (document, relevance_score) in enumerate(
        reranked_documents, start=1
    ):

        # Extract metadata associated with this document
        metadata = document.metadata

        # Get the original PDF filename
        source = metadata.get("source", "Unknown")

        # Get the zero-based page number
        page = metadata.get("page", "Unknown")

        # Convert page number to human-readable numbering
        if isinstance(page, int):
            page += 1

        # Get the section heading
        section = metadata.get("section_heading", "Unknown")

        # Add a source label to the document text
        labeled_document = (
            f"[Source {index}]\n"
            f"{document.page_content}"
        )

        context_parts.append(labeled_document)

        # Create a readable citation
        citation = (
            f"[{index}] {source} | "
            f"Page {page} | "
            f"Section: {section}"
        )

        citations.append(citation)

    # Combine all labeled documents into one context
    context = "\n\n".join(context_parts)

    # Combine citations into one string
    formatted_citations = "\n".join(citations)

    return context, formatted_citations


# ==========================================
# STEP 3: GENERATE ANSWER USING GEMINI
# ==========================================

def generate_answer(question, context, citations):

    # Make sure the Gemini API key exists
    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is missing. "
            "Add it to your .env file."
        )

    # Create the Gemini API client
    client = genai.Client(api_key=GEMINI_API_KEY)

    # Give Gemini clear instructions for answering
    prompt = f"""
You are a helpful AI assistant for answering questions
from company documents.

Follow these rules carefully:

1. Answer using ONLY the provided context.
2. Do not invent facts or information.
3. If the answer is not available in the context,
   clearly say that the documents do not contain the answer.
4. Keep the answer clear and concise.
5. Add inline source references such as [1] or [2]
   when using information from a document.
6. Only cite sources that support your answer.

USER QUESTION:
{question}

RETRIEVED CONTEXT:
{context}

AVAILABLE SOURCES:
{citations}

Now answer the user's question using the context above.
"""

    # Send the prompt to Gemini
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    # Extract the generated answer
    answer = response.text

    # Handle an empty model response
    if not answer:
        raise RuntimeError("Gemini returned an empty response.")

    return answer


# ==========================================
# STEP 4: COMPLETE RAG PIPELINE
# ==========================================

def answer_question(question, retrieval_k=5, final_k=3):

    # Import existing project functions
    from app.hybrid_retrieval import hybrid_search

    from app.reranking import (
        prepare_document_pairs,
        calculate_relevance_scores,
        combine_documents_with_scores,
        sort_documents_by_relevance
    )

    # --------------------------------------
    # A. HYBRID RETRIEVAL
    # --------------------------------------

    print("\nSearching documents using Hybrid Search...")

    retrieved_documents = hybrid_search(
        question,
        k=retrieval_k
    )

    if not retrieved_documents:
        return {
            "answer": "I could not find relevant information in the documents.",
            "citations": ""
        }

    # --------------------------------------
    # B. PREPARE QUESTION-DOCUMENT PAIRS
    # --------------------------------------

    pairs = prepare_document_pairs(
        question,
        retrieved_documents
    )

    # --------------------------------------
    # C. CROSS-ENCODER SCORING
    # --------------------------------------

    print("Reranking retrieved documents...")

    scores = calculate_relevance_scores(pairs)

    scored_documents = combine_documents_with_scores(
        retrieved_documents,
        scores
    )

    # --------------------------------------
    # D. SELECT TOP RELEVANT DOCUMENTS
    # --------------------------------------

    reranked_documents = sort_documents_by_relevance(
        scored_documents,
        top_k=final_k
    )

    # --------------------------------------
    # E. BUILD CONTEXT AND CITATIONS
    # --------------------------------------

    print("Building context...")

    context, citations = prepare_labeled_context(
        reranked_documents
    )

    # --------------------------------------
    # F. GENERATE ANSWER USING GEMINI
    # --------------------------------------

    print("Generating answer using Gemini...")

    answer = generate_answer(
        question,
        context,
        citations
    )

    # Return answer and source citations
    return {
        "answer": answer,
        "citations": citations
    }


# ==========================================
# STEP 5: TEST THE COMPLETE RAG PIPELINE
# ==========================================

if __name__ == "__main__":

    # Sample user question
    question = "What is the API endpoint for submitting leave requests?"

    # Run the complete RAG pipeline
    result = answer_question(question)

    # Display the generated answer
    print("\n========== FINAL ANSWER ==========")
    print(result["answer"])

    # Display the source citations
    print("\n========== SOURCE CITATIONS ==========")
    print(result["citations"])
