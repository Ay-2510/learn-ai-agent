
from langchain_ollama import ChatOllama

from src.retriever import HybridRetriever

from src.config import LLM_MODEL


# Initialize retriever
retriever = HybridRetriever()


# Initialize LLM
llm = ChatOllama(
    model=LLM_MODEL,
    temperature=0
)


SYSTEM_PROMPT = """
You are a technical Knowledge Assistant.

Your job is to answer questions using
ONLY the supplied document context.

STRICT RULES:

1. Never invent information.
2. Never use assumptions.
3. Do not use external knowledge.
4. If the answer is not available in the
   supplied documents, respond:

   I don't know based on the available documents.

5. Every factual answer must contain citations.

6. Use citation identifiers exactly as provided:
   [S1], [S2], [S3], etc.

7. Never invent source names or page numbers.

8. If the context does not support an answer,
   clearly state that the information is unavailable.

9. Give clear and concise technical answers.
"""


def ask_question(question):

    # STEP 1: Retrieve relevant chunks
    retrieved_docs = retriever.retrieve(question)

    if not retrieved_docs:

        return {
            "question": question,
            "answer": (
                "I don't know based on the available documents."
            ),
            "sources": [],
            "contexts": []
        }

    # STEP 2: Prepare context and source mapping
    context_parts = []

    sources = []

    for index, doc in enumerate(retrieved_docs, start=1):

        source_id = f"S{index}"

        source_name = doc.metadata.get(
            "source",
            "Unknown"
        )

        page_number = doc.metadata.get(
            "page",
            "Unknown"
        )

        chunk_id = doc.metadata.get(
            "chunk_id",
            "Unknown"
        )

        context_parts.append(
            f"""
            [{source_id}]

            Source: {source_name}

            Page: {page_number}

            Chunk ID: {chunk_id}

            Content:
            {doc.page_content}
            """
        )

        sources.append({
            "citation": f"[{source_id}]",
            "source": source_name,
            "page": page_number,
            "chunk_id": chunk_id,
            "content": doc.page_content
        })

    context = "\n\n".join(context_parts)

    # STEP 3: Construct prompt
    prompt = f"""
    {SYSTEM_PROMPT}

    DOCUMENT CONTEXT:

    {context}

    USER QUESTION:

    {question}

    ANSWER:
    """

    # STEP 4: Generate answer
    response = llm.invoke(prompt)

    answer = response.content

    # STEP 5: Return answer and citations
    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "contexts": [
            doc.page_content
            for doc in retrieved_docs
        ]
    }
