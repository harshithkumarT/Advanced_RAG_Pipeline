from langchain_core.documents import Document

def extract_document_content(rernaked_documents):

    #Store the extracted text form each document
    extracted_content = [] 

    #Loop thorugh the reranked documents
    for document, relavance_score in rernaked_documents:

        #Get the actual text stored inside the Document
        content = document.page_content

        #Add the text to our list
        extracted_content.append(content)

    return extracted_content

def build_context(extracted_content):

    # Combine all document text with two newline characters
    context = "\n\n".join(extracted_content)

    # Return the combined context
    return context

def extract_sources(reranked_documents):

    # Store source information for all retrieved documents
    sources = []

    # Process each reranked document
    for document, relevance_score in reranked_documents:

        # Extract metadata from the document
        metadata = document.metadata

        # Create a dictionary containing source details
        source = {
            "source": metadata.get("source", "Unknown"),
            "page": metadata.get("page", "Unknown"),
            "section": metadata.get("section_heading", "Unknown")
        }

        # Store the source information
        sources.append(source)

    # Return all source details
    return sources

def format_sources(sources):

    # Store formatted citations
    formatted_sources = []

    # Process each source dictionary
    for index, source in enumerate(sources, start=1):

        # Convert zero-based page number to human-readable page number
        page_number = source["page"]

        if isinstance(page_number, int):
            page_number += 1

        # Build a readable citation
        citation = (
            f"[{index}] {source['source']} | "
            f"Page {page_number} | "
            f"Section: {source['section']}"
        )

        formatted_sources.append(citation)

    # Combine citations into one string
    return "\n".join(formatted_sources)

def build_rag_context(reranked_documents):

    # Extract text from the reranked documents
    extracted_content = extract_document_content(reranked_documents)

    # Combine the extracted text into one context
    context = build_context(extracted_content)

    # Extract source metadata
    sources = extract_sources(reranked_documents)

    # Format metadata into readable citations
    formatted_sources = format_sources(sources)

    # Return both context and citations
    return context, formatted_sources

if __name__ == "__main__":

    # Import our hybrid search and reranking functions
    from app.hybrid_retrieval import hybrid_search
    from app.reranking import (
        prepare_document_pairs,
        calculate_relevance_scores,
        combine_documents_with_scores,
        sort_documents_by_relevance
    )

    # Define a sample question
    question = "What is the API endpoint for submitting leave requests?"

    # Retrieve candidate documents using Hybrid Search
    retrieved_documents = hybrid_search(question, k=5)

    # Prepare question-document pairs
    pairs = prepare_document_pairs(question, retrieved_documents)

    # Calculate Cross-Encoder relevance scores
    scores = calculate_relevance_scores(pairs)

    # Combine documents with their relevance scores
    scored_documents = combine_documents_with_scores(
        retrieved_documents, scores
    )

    # Select the top 3 reranked documents
    reranked_documents = sort_documents_by_relevance(
        scored_documents, top_k=3
    )

    # Extract the actual text from the reranked documents
    extracted_content = extract_document_content(reranked_documents)

    # Combine all extracted document content into one context
    context = build_context(extracted_content)

    # Extract source information from reranked documents
    sources = extract_sources(reranked_documents)

    # Convert source dictionaries into readable citations
    formatted_sources = format_sources(sources)

    # Display formatted citations
    print("\nFORMATTED SOURCES:")
    print(formatted_sources)

    # Display the extracted source information
    print("\nDOCUMENT SOURCES:")

    for source in sources:
        print(source)

    # Display the final combined context
    print("\nFINAL CONTEXT:")
    print(context)

        # Build the final RAG context and source citations
    context, citations = build_rag_context(reranked_documents)

    # Display the final context
    print("\n========== FINAL RAG CONTEXT ==========")
    print(context)

    # Display the source citations
    print("\n========== SOURCE CITATIONS ==========")
    print(citations)