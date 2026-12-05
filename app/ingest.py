
import re
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.embeddings import save_chunks_to_chroma


# ==========================================
# STEP 1: CONFIGURATION
# ==========================================

DATA_FOLDER = Path("data")

pdf_files = list(DATA_FOLDER.glob("*.pdf"))

print("Total PDF files found:", len(pdf_files))


# ==========================================
# STEP 2: LOAD ALL PDF DOCUMENTS
# ==========================================

all_documents = []

for pdf_file in pdf_files:
    print(f"\nLoading: {pdf_file.name}")

    loader = PyPDFLoader(str(pdf_file))
    documents = loader.load()

    all_documents.extend(documents)

print("\nTotal pages loaded:", len(all_documents))


# ==========================================
# STEP 3: CLEAN EXTRACTED TEXT
# ==========================================

def clean_text(text):
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


for document in all_documents:
    document.page_content = clean_text(document.page_content)


# ==========================================
# STEP 4: EXTRACT METADATA
# ==========================================

def extract_metadata(document):

    text = document.page_content

    file_name = document.metadata.get("source", "Unknown")

    page_number = document.metadata.get("page", 0) + 1

    # Default metadata values
    category = "General"
    document_id = "N/A"
    department = "N/A"
    version = "N/A"

    # Extract Document ID FIRST
    id_match = re.search(
        r"Document ID:\s*([A-Z]+-\d+)",
        text
    )

    if id_match:
        document_id = id_match.group(1)

    # Identify category using Document ID
    if document_id.startswith("TECH-"):
        category = "Technical Documentation"

    elif document_id.startswith("FIN-"):
        category = "Finance"

    elif document_id.startswith("HR-"):
        category = "Employee Handbook"

    elif "Company Policy" in text:
        category = "Company Policy"

    # Extract department
    department_match = re.search(
        r"Department:\s*([A-Za-z ]+?)(?:\s*\||\n|$)",
        text
    )

    if department_match:
        department = department_match.group(1).strip()

    # Extract version
    version_match = re.search(
        r"Version:\s*([\d.]+)",
        text
    )

    if version_match:
        version = version_match.group(1)

    # Update existing document metadata
    document.metadata.update({
        "file_name": Path(file_name).name,
        "page_number": page_number,
        "category": category,
        "document_id": document_id,
        "department": department,
        "version": version
    })


for document in all_documents:
    extract_metadata(document)


# ==========================================
# STEP 5: DISPLAY EXTRACTED METADATA
# ==========================================

print("\n========== EXTRACTED METADATA ==========")

for document in all_documents:

    print("\n----------------------------------")
    print("File:", document.metadata["file_name"])
    print("Page:", document.metadata["page_number"])
    print("Category:", document.metadata["category"])
    print("Document ID:", document.metadata["document_id"])
    print("Department:", document.metadata["department"])
    print("Version:", document.metadata["version"])
    print("Content:", document.page_content[:200])


# ==========================================
# STEP 6: CHUNK SIZE EXPERIMENT
# ==========================================

print("\n========== CHUNK SIZE EXPERIMENT ==========")

for size in [200, 500, 1000]:

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_documents(all_documents)

    print(f"\nChunk size: {size}")
    print("Total chunks:", len(chunks))


# ==========================================
# STEP 7: DOCUMENT INPUT CHECK
# ==========================================

print("\n========== DOCUMENT INPUT CHECK ==========")

print("Total documents:", len(all_documents))

for index, document in enumerate(all_documents, start=1):

    print(f"\nDocument {index}")
    print("File:", document.metadata["file_name"])
    print("Page:", document.metadata["page_number"])
    print("Content preview:", document.page_content[:100])


# ==========================================
# STEP 8: DEFINE SECTION HEADINGS
# ==========================================

SECTION_HEADINGS = [

    # Technical Documentation
    "System Overview",
    "Technology Stack",
    "API Authentication",
    "Leave Request API",
    "Backup and Availability",

    # Finance Documents
    "Expense Reimbursement Policy",
    "Approval Limits",
    "Payroll Schedule",
    "Purchase and Vendor Payments",
    "Budget Review",

    # Employee Handbook
    "Working Hours and Attendance",
    "Annual and Sick Leave",
    "Remote Work",
    "Code of Conduct",
    "Learning and Development",

    # Company Policy
    "Working Hours",
    "Annual Leave",
    "Sick Leave",
    "Work From Home",
    "Salary"
]


# ==========================================
# STEP 9: EXTRACT SECTIONS FROM EACH PAGE
# ==========================================

def extract_sections(document):

    lines = document.page_content.split("\n")

    sections = []

    current_heading = "General"
    current_content = []

    for line in lines:

        cleaned_line = line.strip()

        if not cleaned_line:
            continue

        if cleaned_line in SECTION_HEADINGS:

            if current_content:
                sections.append({
                    "heading": current_heading,
                    "content": "\n".join(current_content)
                })

            current_heading = cleaned_line
            current_content = [cleaned_line]

        else:
            current_content.append(cleaned_line)

    if current_content:
        sections.append({
            "heading": current_heading,
            "content": "\n".join(current_content)
        })

    return sections


# ==========================================
# STEP 10: CONVERT SECTIONS INTO DOCUMENTS
# ==========================================

section_documents = []

for document in all_documents:

    sections = extract_sections(document)

    for section in sections:

        section_metadata = document.metadata.copy()

        section_metadata["section_heading"] = section["heading"]

        section_document = Document(
            page_content=section["content"],
            metadata=section_metadata
        )

        section_documents.append(section_document)


# ==========================================
# STEP 11: DISPLAY SECTION RESULTS
# ==========================================

print("\n========== SECTION DOCUMENT RESULTS ==========")

print("Total section documents:", len(section_documents))

for index, section_document in enumerate(
    section_documents,
    start=1
):

    print("\n----------------------------------")
    print("Section Document:", index)
    print("File:", section_document.metadata["file_name"])
    print("Page:", section_document.metadata["page_number"])
    print("Category:", section_document.metadata["category"])
    print("Document ID:", section_document.metadata["document_id"])
    print("Department:", section_document.metadata["department"])
    print("Section:", section_document.metadata["section_heading"])

    print("\nContent:")
    print(section_document.page_content)


# ==========================================
# STEP 12: FINAL DOCUMENT-AWARE CHUNKING
# ==========================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", " ", ""]
)

final_chunks = text_splitter.split_documents(section_documents)


# ==========================================
# STEP 13: STORE CHUNKS IN CHROMADB
# ==========================================

vector_store = save_chunks_to_chroma(final_chunks)


# ==========================================
# STEP 14: DISPLAY FINAL CHUNKS
# ==========================================

print("\n========== FINAL DOCUMENT-AWARE CHUNKS ==========")

print("Total section documents:", len(section_documents))
print("Total chunks created:", len(final_chunks))

for index, chunk in enumerate(final_chunks, start=1):

    print("\n----------------------------------")
    print("Chunk:", index)
    print("File:", chunk.metadata["file_name"])
    print("Page:", chunk.metadata["page_number"])
    print("Category:", chunk.metadata["category"])
    print("Document ID:", chunk.metadata["document_id"])
    print("Department:", chunk.metadata["department"])
    print("Section:", chunk.metadata["section_heading"])

    print("\nContent:")
    print(chunk.page_content)


# ==========================================
# STEP 15: FINAL SUMMARY
# ==========================================

print("\n========== INGESTION SUMMARY ==========")

print("PDF files:", len(pdf_files))
print("Pages loaded:", len(all_documents))
print("Section documents:", len(section_documents))
print("Final chunks:", len(final_chunks))

print("\nDocument-aware chunking completed successfully!")
