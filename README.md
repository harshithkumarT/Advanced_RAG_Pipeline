# Advanced RAG PDF Question Answering System

An advanced Retrieval-Augmented Generation (RAG) application that answers questions from multiple PDF documents using hybrid retrieval, cross-encoder reranking, and Google's Gemini LLM.

## Features

- Multi-PDF document ingestion using PyPDFLoader
- Document cleaning and metadata extraction
- Text chunking with overlap
- Embedding generation using Sentence Transformers
- Persistent vector storage using ChromaDB
- Semantic similarity search
- Maximum Marginal Relevance (MMR) retrieval
- BM25 keyword-based retrieval
- Hybrid search using Reciprocal Rank Fusion (RRF)
- Cross-encoder reranking
- Context construction with source metadata
- Source citations with document names, pages, and sections
- Grounded answer generation using Google Gemini

## Architecture

```text
PDF Documents
     |
     v
Document Ingestion
     |
     v
Text Cleaning and Metadata Extraction
     |
     v
Text Chunking
     |
     v
Embedding Generation
     |
     v
ChromaDB
     |
     v
Hybrid Retrieval (Vector Search + BM25)
     |
     v
Reciprocal Rank Fusion
     |
     v
Cross-Encoder Reranking
     |
     v
Context Construction
     |
     v
Gemini LLM
     |
     v
Answer with Source Citations
```

## Tech Stack

- Python
- LangChain
- Hugging Face Sentence Transformers
- ChromaDB
- BM25 (`rank-bm25`)
- Cross-Encoder
- Google Gemini API
- python-dotenv

## Project Structure

```text
advanced-rag/
├── app/
│   ├── __init__.py
│   ├── ingest.py
│   ├── embeddings.py
│   ├── retrieval.py
│   ├── test_retrieval.py
│   ├── test_mmr.py
│   ├── bm25_retrieval.py
│   ├── test_bm25.py
│   ├── hybrid_retrieval.py
│   ├── reranking.py
│   ├── context_builder.py
│   └── answer_generator.py
├── data/
│   ├── TechNova_Company_Policy.pdf
│   └── technova_sample_documents.pdf
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/advanced-rag-pdf-qa.git
cd advanced-rag-pdf-qa
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy the example environment file:

```bash
cp .env.example .env
```

Add your Google Gemini API key to `.env`:

```env
GEMINI_API_KEY=your_actual_api_key
GEMINI_MODEL=gemini-3.8-flash
```

Never commit your actual `.env` file or expose your API key.

### 5. Ingest PDF documents

Place PDF documents inside the `data/` directory, then run:

```bash
python -m app.ingest
```

This processes the documents, generates chunks and embeddings, and stores them in ChromaDB.

### 6. Ask questions

Run:

```bash
python -m app.answer_generator
```

The system retrieves relevant documents, reranks them, builds context, and generates a grounded answer with source citations using Gemini.

## Example

**Question:**

What is the API endpoint for submitting leave requests?

**Generated Answer:**

The API endpoint for submitting a leave request is `POST /api/leave-requests`.

The answer includes source citations identifying the document, page, and section.

## Important Notes

- The `chroma_db/` directory is generated locally during ingestion and is not committed.
- Run ingestion after cloning to rebuild the vector database.
- The `venv/` directory and `.env` file are excluded from Git.
- A valid Google Gemini API key is required for answer generation.

## Future Improvements

- Interactive web interface
- Conversation memory
- Streaming responses
- Retrieval evaluation
- Automated testing
- Docker deployment
