"""
10b - Reranking & Fusion Agent
Advanced RAG agent demonstrating:
  1. Multi-query generation (query expansion)
  2. Reciprocal Rank Fusion (RRF) of multiple retrieval results
  3. LLM-based semantic reranking (cross-encoder style)
  4. Context-aware answer generation

Supports: OpenAI (paid) | Groq (open source)
"""

import os
import json
import math
from typing import List, Dict, Tuple
from dataclasses import dataclass, field
from openai import OpenAI
from groq import Groq


# ── Data Structures ───────────────────────────────────────────────────────────
@dataclass
class Document:
    id: str
    content: str
    metadata: dict = field(default_factory=dict)
    score: float = 0.0


@dataclass
class RankedResult:
    document: Document
    rrf_score: float
    llm_score: float
    final_score: float
    reasoning: str = ""


# ── Mock Document Store ───────────────────────────────────────────────────────
DOCUMENT_STORE: List[Document] = [
    Document("d1", "Python is a high-level programming language known for simplicity and readability. It was created by Guido van Rossum in 1991.", {"topic": "programming", "year": 1991}),
    Document("d2", "Machine learning is a subset of AI that enables systems to learn from data without being explicitly programmed.", {"topic": "AI"}),
    Document("d3", "Neural networks are computational models inspired by the human brain, used in deep learning applications.", {"topic": "AI"}),
    Document("d4", "Python is widely used in data science, machine learning, web development, and automation tasks.", {"topic": "programming"}),
    Document("d5", "TensorFlow and PyTorch are the leading deep learning frameworks, both with Python APIs.", {"topic": "frameworks"}),
    Document("d6", "Large language models (LLMs) like GPT-4 are trained on vast text corpora using transformer architectures.", {"topic": "LLMs"}),
    Document("d7", "Retrieval-Augmented Generation (RAG) combines search systems with language models for improved accuracy.", {"topic": "RAG"}),
    Document("d8", "Vector databases like Pinecone and ChromaDB store embeddings for semantic similarity search.", {"topic": "databases"}),
    Document("d9", "The transformer architecture, introduced in 'Attention is All You Need' (2017), revolutionized NLP.", {"topic": "AI", "year": 2017}),
    Document("d10", "Python's ecosystem includes NumPy, Pandas, Scikit-learn, and many other scientific computing libraries.", {"topic": "programming"}),
]


# ── LLM Helper ───────────────────────────────────────────────────────────────
def get_client(provider: str):
    if provider == "openai":
        return OpenAI(api_key=os.environ["OPENAI_API_KEY"]), "gpt-4o"
    return Groq(api_key=os.environ["GROQ_API_KEY"]), "llama-3.3-70b-versatile"


# ── Retrieval System (BM25-like keyword scoring) ──────────────────────────────
def keyword_search(query: str, docs: List[Document], top_k: int = 5) -> List[Tuple[Document, float]]:
    """Simple TF-based keyword search (replace with real BM25/vector search)."""
    query_terms = set(query.lower().split())
    scored = []
    for doc in docs:
        doc_terms = doc.content.lower().split()
        tf = sum(doc_terms.count(t) for t in query_terms) / (len(doc_terms) + 1)
        score = tf * (1 + len(query_terms.intersection(set(doc_terms))))
        scored.append((doc, score))
    return sorted(scored, key=lambda x: x[1], reverse=True)[:top_k]


# ── Reciprocal Rank Fusion ────────────────────────────────────────────────────
def reciprocal_rank_fusion(
    ranked_lists: List[List[Tuple[Document, float]]],
    k: int = 60,
) -> Dict[str, float]:
    """
    RRF formula: score(d) = Σ 1/(k + rank(d))
    Merges multiple ranked lists into a single unified ranking.
    """
    rrf_scores: Dict[str, float] = {}
    for ranked_list in ranked_lists:
        for rank, (doc, _) in enumerate(ranked_list, start=1):
            rrf_scores[doc.id] = rrf_scores.get(doc.id, 0.0) + 1.0 / (k + rank)
    return rrf_scores


# ── Reranking & Fusion Agent ──────────────────────────────────────────────────
class RerankingFusionAgent:
    def __init__(self, provider: str = "openai", top_k_retrieve: int = 5, top_k_rerank: int = 3):
        self.client, self.model = get_client(provider)
        self.top_k_retrieve = top_k_retrieve
        self.top_k_rerank = top_k_rerank
        self.docs = DOCUMENT_STORE

    # Step 1: Multi-query expansion
    def expand_query(self, original_query: str) -> List[str]:
        print(f"  📝 Expanding query: '{original_query}'")
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a query expansion expert. Generate 3 alternative versions of the query "
                        "to improve information retrieval. Return a JSON array of 3 strings."
                    ),
                },
                {"role": "user", "content": f"Expand: {original_query}"},
            ],
            response_format={"type": "json_object"} if "gpt" in self.model else None,
        )
        raw = response.choices[0].message.content
        try:
            raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            data = json.loads(raw)
            variants = data if isinstance(data, list) else list(data.values())[0]
        except Exception:
            variants = [original_query]
        return [original_query] + variants[:3]

    # Step 2: Multi-retrieval + RRF
    def retrieve_and_fuse(self, queries: List[str]) -> List[Document]:
        print(f"  🔍 Retrieving across {len(queries)} queries...")
        ranked_lists = []
        for q in queries:
            results = keyword_search(q, self.docs, top_k=self.top_k_retrieve)
            ranked_lists.append(results)

        # RRF fusion
        rrf_scores = reciprocal_rank_fusion(ranked_lists)

        # Create ID → Document map
        doc_map = {d.id: d for d in self.docs}

        # Sort by RRF score
        top_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:self.top_k_retrieve]
        fused = []
        for doc_id, score in top_docs:
            doc = doc_map[doc_id]
            doc.score = score
            fused.append(doc)

        print(f"  🔀 RRF fused {len(fused)} unique documents from {len(ranked_lists)} result sets")
        return fused

    # Step 3: LLM-based semantic reranking
    def llm_rerank(self, query: str, docs: List[Document]) -> List[RankedResult]:
        print(f"  🎯 LLM reranking {len(docs)} documents...")
        doc_list = "\n\n".join(
            f"[{i+1}] ID={d.id}\nContent: {d.content}"
            for i, d in enumerate(docs)
        )
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a relevance judge. Score each document 0-10 for relevance to the query. "
                        "Return JSON: {\"rankings\": [{\"id\": str, \"score\": float, \"reasoning\": str}]}"
                    ),
                },
                {"role": "user", "content": f"Query: {query}\n\nDocuments:\n{doc_list}"},
            ],
            response_format={"type": "json_object"} if "gpt" in self.model else None,
        )
        raw = response.choices[0].message.content
        raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            rankings = json.loads(raw).get("rankings", [])
        except Exception:
            rankings = [{"id": d.id, "score": 5.0, "reasoning": "N/A"} for d in docs]

        doc_map = {d.id: d for d in docs}
        results = []
        for r in rankings:
            doc = doc_map.get(r["id"])
            if not doc:
                continue
            rrf_score = doc.score
            llm_score = r.get("score", 5.0) / 10.0
            final_score = 0.4 * rrf_score * 100 + 0.6 * llm_score * 10
            results.append(RankedResult(
                document=doc,
                rrf_score=rrf_score,
                llm_score=llm_score,
                final_score=final_score,
                reasoning=r.get("reasoning", ""),
            ))

        results.sort(key=lambda x: x.final_score, reverse=True)
        return results[:self.top_k_rerank]

    # Step 4: Generate answer from top documents
    def generate_answer(self, query: str, ranked: List[RankedResult]) -> str:
        context = "\n\n".join(
            f"[Source {i+1}, relevance={r.final_score:.2f}]\n{r.document.content}"
            for i, r in enumerate(ranked)
        )
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "Answer questions using only the provided context. Be accurate and concise."},
                {"role": "user", "content": f"Question: {query}\n\nContext:\n{context}"},
            ],
        )
        return response.choices[0].message.content

    # Main pipeline
    def run(self, query: str) -> dict:
        print(f"\n{'='*60}")
        print(f"🔄 Reranking & Fusion Agent")
        print(f"Query: {query}")
        print(f"{'='*60}")

        expanded_queries = self.expand_query(query)
        fused_docs = self.retrieve_and_fuse(expanded_queries)
        ranked_results = self.llm_rerank(query, fused_docs)
        answer = self.generate_answer(query, ranked_results)

        print(f"\n📊 Top {len(ranked_results)} documents after reranking:")
        for i, r in enumerate(ranked_results):
            print(f"  {i+1}. [{r.document.id}] final={r.final_score:.3f} | rrf={r.rrf_score:.4f} | llm={r.llm_score:.2f}")
            print(f"     Reason: {r.reasoning[:80]}")

        return {
            "query": query,
            "expanded_queries": expanded_queries,
            "top_documents": [r.document.content for r in ranked_results],
            "answer": answer,
        }


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="openai", choices=["openai", "groq"])
    args = parser.parse_args()

    agent = RerankingFusionAgent(provider=args.provider)
    result = agent.run("How is Python used in machine learning?")
    print(f"\n{'='*60}\n💬 Final Answer:\n{result['answer']}")
