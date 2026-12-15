
import hashlib
from pathlib import Path

import chromadb
import ollama
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DOCUMENTS_DIR = Path("documents")
DATABASE_DIR = "./chroma_data"

EMBEDDING_MODEL = "nomic-embed-text"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 5


# --------------------------------------------------
# 2. INITIALIZE CHROMA
# --------------------------------------------------

client = chromadb.PersistentClient(path=DATABASE_DIR)


def get_collection(name):
    """Create or retrieve a cosine-similarity collection."""
    try:
        return client.get_collection(name)
    except Exception:
        return client.create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"}
        )


fixed_collection = get_collection("docs_fixed")
recursive_collection = get_collection("docs_recursive")


# --------------------------------------------------
# 3. READ PDF FILES
# --------------------------------------------------

def load_pdf_pages():
    """Return text and metadata for every non-empty PDF page."""
    pages = []

    pdf_files = list(DOCUMENTS_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            "No PDF files found in the documents folder."
        )

    for pdf_path in pdf_files:
        reader = PdfReader(str(pdf_path))

        print(f"Reading {pdf_path.name}: {len(reader.pages)} pages")

        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            page_text = page_text.strip()

            if page_text:
                pages.append({
                    "text": page_text,
                    "source": pdf_path.name,
                    "page": page_number
                })

    if not pages:
        raise ValueError(
            "No extractable text found. Check whether the PDFs "
            "contain scanned images that need OCR."
        )

    return pages


# --------------------------------------------------
# 4. CHUNKING STRATEGY A: FIXED-SIZE
# --------------------------------------------------

def fixed_chunks(text):
    """Split text into overlapping character-based chunks."""
    chunks = []
    start = 0

    step = CHUNK_SIZE - CHUNK_OVERLAP

    while start < len(text):
        chunk = text[start:start + CHUNK_SIZE].strip()

        if chunk:
            chunks.append(chunk)

        start += step

    return chunks


# --------------------------------------------------
# 5. CHUNKING STRATEGY B: RECURSIVE
# --------------------------------------------------

recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""]
)


def recursive_chunks(text):
    """Split text using meaningful separators where possible."""
    return recursive_splitter.split_text(text)


# --------------------------------------------------
# 6. GENERATE EMBEDDINGS WITH OLLAMA
# --------------------------------------------------

def generate_embeddings(texts):
    """Convert multiple text chunks into numerical vectors."""
    if not texts:
        return []

    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input=texts
    )

    return response["embeddings"]


# --------------------------------------------------
# 7. PREPARE CHUNKS AND METADATA
# --------------------------------------------------

def prepare_records(pages, chunking_function, strategy):
    ids = []
    documents = []
    metadatas = []

    for page in pages:
        chunks = chunking_function(page["text"])

        for index, chunk in enumerate(chunks):
            unique_text = (
                f"{strategy}|{page['source']}|"
                f"{page['page']}|{index}|{chunk}"
            )

            chunk_id = hashlib.sha256(
                unique_text.encode("utf-8")
            ).hexdigest()

            ids.append(chunk_id)
            documents.append(chunk)

            metadatas.append({
                "source": page["source"],
                "page": page["page"],
                "strategy": strategy,
                "chunk_index": index
            })

    return ids, documents, metadatas


# --------------------------------------------------
# 8. INGEST DOCUMENTS INTO BOTH COLLECTIONS
# --------------------------------------------------

def ingest_documents():
    pages = load_pdf_pages()

    print(f"\nExtracted {len(pages)} non-empty pages.")

    strategies = [
        (
            fixed_collection,
            fixed_chunks,
            "fixed"
        ),
        (
            recursive_collection,
            recursive_chunks,
            "recursive"
        )
    ]

    for collection, chunk_function, strategy in strategies:
        ids, documents, metadatas = prepare_records(
            pages,
            chunk_function,
            strategy
        )

        if not documents:
            print(f"No chunks created for {strategy}.")
            continue

        # Create vectors in manageable batches.
        batch_size = 64

        for start in range(0, len(documents), batch_size):
            end = start + batch_size

            batch_docs = documents[start:end]
            batch_ids = ids[start:end]
            batch_metadata = metadatas[start:end]

            batch_embeddings = generate_embeddings(batch_docs)

            collection.upsert(
                ids=batch_ids,
                documents=batch_docs,
                metadatas=batch_metadata,
                embeddings=batch_embeddings
            )

        print(
            f"{strategy}: stored {len(documents)} chunks "
            f"in collection '{collection.name}'"
        )

    print("\nIngestion completed.")


# --------------------------------------------------
# 9. SEMANTIC SEARCH WITH OPTIONAL METADATA FILTER
# --------------------------------------------------

def search_documents(
    question,
    collection_name="docs_recursive",
    top_k=TOP_K,
    source=None
):
    if collection_name == "docs_fixed":
        collection = fixed_collection
    elif collection_name == "docs_recursive":
        collection = recursive_collection
    else:
        raise ValueError(
            "collection_name must be docs_fixed or docs_recursive"
        )

    if collection.count() == 0:
        raise ValueError(
            f"{collection_name} is empty. Run ingestion first."
        )

    query_embedding = generate_embeddings([question])[0]

    query_args = {
        "query_embeddings": [query_embedding],
        "n_results": min(top_k, collection.count()),
        "include": ["documents", "metadatas", "distances"]
    }

    # Optional metadata filter.
    if source:
        query_args["where"] = {"source": source}

    results = collection.query(**query_args)

    matches = []

    for i, document in enumerate(results["documents"][0]):
        distance = results["distances"][0][i]

        # Collections use cosine distance.
        similarity = 1.0 - distance

        match = {
            "rank": i + 1,
            "similarity": similarity,
            "text": document,
            "metadata": results["metadatas"][0][i]
        }

        matches.append(match)

    return matches


# --------------------------------------------------
# 10. DISPLAY TOP RESULTS
# --------------------------------------------------

def display_results(results):
    if not results:
        print("No matching documents found.")
        return

    for result in results:
        metadata = result["metadata"]

        print("\n" + "=" * 65)
        print(f"Rank:       {result['rank']}")
        print(f"Similarity: {result['similarity']:.4f}")
        print(f"Source:     {metadata['source']}")
        print(f"Page:       {metadata['page']}")
        print(f"Chunk:      {metadata['chunk_index']}")
        print("-" * 65)
        print(result["text"])


# --------------------------------------------------
# 11. INTERACTIVE SEARCH
# --------------------------------------------------

def run_search():
    print("\nDocument Semantic Search")
    print("Type 'exit' to stop.")

    while True:
        question = input("\nEnter your question: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        strategy = input(
            "Strategy (fixed/recursive, default recursive): "
        ).strip().lower()

        if strategy not in ("fixed", "recursive"):
            strategy = "recursive"

        source = input(
            "Source PDF filter (press Enter for all documents): "
        ).strip()

        collection_name = (
            "docs_fixed" if strategy == "fixed"
            else "docs_recursive"
        )

        try:
            results = search_documents(
                question=question,
                collection_name=collection_name,
                top_k=TOP_K,
                source=source or None
            )

            display_results(results)

        except Exception as error:
            print(f"Search failed: {error}")


# --------------------------------------------------
# 12. MAIN MENU
# --------------------------------------------------

if __name__ == "__main__":
    print("1. Ingest/re-ingest PDF documents")
    print("2. Search existing collections")

    choice = input("Choose 1 or 2: ").strip()

    try:
        if choice == "1":
            ingest_documents()
        elif choice == "2":
            run_search()
        else:
            print("Invalid choice.")
    except Exception as error:
        print(f"Error: {error}")
