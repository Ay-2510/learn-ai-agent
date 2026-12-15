
import json
import re

from rank_bm25 import BM25Okapi

from langchain_core.documents import Document

from langchain_chroma import Chroma

from langchain_ollama import OllamaEmbeddings

from sentence_transformers import CrossEncoder

from src.config import (
    CHROMA_DIR,
    EMBEDDING_MODEL,
    COLLECTION_NAME,
    VECTOR_TOP_K,
    BM25_TOP_K,
    FINAL_TOP_K,
    RERANK_MODEL
)


def tokenize(text):

    return re.findall(
        r"[a-zA-Z0-9_]+",
        text.lower()
    )


class HybridRetriever:

    def __init__(self):

        # Load embedding model
        self.embeddings = OllamaEmbeddings(
            model=EMBEDDING_MODEL
        )

        # Load Chroma database
        self.vectorstore = Chroma(
            persist_directory=str(CHROMA_DIR),
            embedding_function=self.embeddings,
            collection_name=COLLECTION_NAME
        )

        # Load saved chunks
        chunks_file = CHROMA_DIR / "chunks.json"

        with open(
            chunks_file,
            "r",
            encoding="utf-8"
        ) as file:

            raw_chunks = json.load(file)

        self.documents = []

        for item in raw_chunks:

            self.documents.append(
                Document(
                    page_content=item["page_content"],
                    metadata=item["metadata"]
                )
            )

        # Create BM25 index
        self.tokenized_corpus = [
            tokenize(doc.page_content)
            for doc in self.documents
        ]

        self.bm25 = BM25Okapi(
            self.tokenized_corpus
        )

        # Load cross-encoder
        self.reranker = CrossEncoder(
            RERANK_MODEL
        )

        print("Hybrid retriever initialized!")

    def vector_search(self, question):

        return self.vectorstore.similarity_search(
            question,
            k=VECTOR_TOP_K
        )

    def keyword_search(self, question):

        query_tokens = tokenize(question)

        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True
        )

        results = []

        for index in ranked_indices[:BM25_TOP_K]:

            if scores[index] > 0:

                results.append(
                    self.documents[index]
                )

        return results

    def reciprocal_rank_fusion(
        self,
        vector_results,
        keyword_results
    ):

        fused_scores = {}

        document_lookup = {}

        rankings = [
            vector_results,
            keyword_results
        ]

        k = 60

        for ranking in rankings:

            for rank, doc in enumerate(ranking, start=1):

                doc_id = doc.metadata["chunk_id"]

                document_lookup[doc_id] = doc

                if doc_id not in fused_scores:
                    fused_scores[doc_id] = 0

                fused_scores[doc_id] += (
                    1 / (k + rank)
                )

        sorted_ids = sorted(
            fused_scores,
            key=lambda doc_id: fused_scores[doc_id],
            reverse=True
        )

        return [
            document_lookup[doc_id]
            for doc_id in sorted_ids
        ]

    def rerank(self, question, candidates):

        if not candidates:
            return []

        pairs = [
            (
                question,
                doc.page_content
            )
            for doc in candidates
        ]

        scores = self.reranker.predict(pairs)

        ranked = sorted(
            zip(candidates, scores),
            key=lambda item: float(item[1]),
            reverse=True
        )

        return [
            doc
            for doc, score in ranked[:FINAL_TOP_K]
        ]

    def retrieve(self, question):

        # 1. Vector search
        vector_results = self.vector_search(
            question
        )

        # 2. Keyword search
        keyword_results = self.keyword_search(
            question
        )

        # 3. Combine rankings
        candidates = self.reciprocal_rank_fusion(
            vector_results,
            keyword_results
        )

        # 4. Re-rank
        final_results = self.rerank(
            question,
            candidates
        )

        return final_results
