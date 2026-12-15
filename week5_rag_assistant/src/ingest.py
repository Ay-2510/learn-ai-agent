
import json
import shutil

from pathlib import Path

from langchain_core.documents import Document

from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from langchain_chroma import Chroma

from langchain_ollama import OllamaEmbeddings

from src.config import (
    DOCUMENTS_DIR,
    CHROMA_DIR,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    COLLECTION_NAME
)


def load_documents():

    documents = []

    for file_path in DOCUMENTS_DIR.iterdir():

        if file_path.suffix.lower() == ".txt":

            text = file_path.read_text(
                encoding="utf-8"
            )

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": file_path.name,
                        "page": 1
                    }
                )
            )

        elif file_path.suffix.lower() == ".pdf":

            loader = PyPDFLoader(str(file_path))

            pdf_documents = loader.load()

            for doc in pdf_documents:
                doc.metadata["source"] = file_path.name

            documents.extend(pdf_documents)

    print("Documents loaded:", len(documents))

    return documents


def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = splitter.split_documents(documents)

    # Give every chunk a unique ID
    for index, chunk in enumerate(chunks):

        chunk.metadata["chunk_id"] = str(index)

    print("Total chunks created:", len(chunks))

    return chunks


def create_vector_database(chunks):

    # Rebuild database from current documents
    if CHROMA_DIR.exists():

        shutil.rmtree(CHROMA_DIR)

    CHROMA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL
    )

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
        collection_name=COLLECTION_NAME,
        ids=[
            chunk.metadata["chunk_id"]
            for chunk in chunks
        ]
    )

    print("Chroma database created successfully!")

    return vectorstore


def save_chunks(chunks):

    # Save text and metadata for BM25 retrieval
    data = []

    for chunk in chunks:

        data.append({
            "page_content": chunk.page_content,
            "metadata": chunk.metadata
        })

    output_file = CHROMA_DIR / "chunks.json"

    with open(output_file, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("Chunk metadata saved!")


def ingest():

    documents = load_documents()

    if not documents:
        raise ValueError("No documents found!")

    chunks = split_documents(documents)

    create_vector_database(chunks)

    save_chunks(chunks)

    print("\nINGESTION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":

    ingest()
