"""Simple RAG engine using SentenceTransformers for embeddings and
a nearest-neighbors vector store for retrieval. Combines retrieved
contexts and calls OpenAI for final answer.

Gracefully degrades if embedder cannot be loaded (e.g., network issues).
"""
from typing import List, Tuple, Optional
import os
import numpy as np
from sklearn.neighbors import NearestNeighbors
import openai

try:
    from sentence_transformers import SentenceTransformer
    EMBEDDER_AVAILABLE = True
except Exception:
    EMBEDDER_AVAILABLE = False
    SentenceTransformer = None


class RAGEngine:
    """Lightweight RAG engine.

    - Uses sentence-transformers to embed texts (if available/network allows)
    - Uses sklearn NearestNeighbors (cosine) as vector index
    - Assembles a prompt and calls OpenAI ChatCompletion
    - Gracefully degrades if embedder cannot be loaded.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.embedder: Optional[object] = None
        self.embedder_error: Optional[str] = None
        self.texts: List[str] = []
        self.ids: List[int] = []
        self.embeddings = None
        self.index = None
        
        # Try to load embedder; if it fails, store error and continue gracefully
        if EMBEDDER_AVAILABLE:
            try:
                self.embedder = SentenceTransformer(model_name)
            except Exception as e:
                self.embedder_error = f"Could not load embedder: {str(e)}"
                self.embedder = None

    def build_index(self, texts: List[str], ids: List[int]):
        """Embed and build a nearest-neighbors index.
        
        If embedder is not available, store texts and return (no indexing).
        """
        self.texts = texts
        self.ids = ids
        
        if self.embedder is None:
            # No embedder available; skip index building
            return
        
        try:
            self.embeddings = np.array(self.embedder.encode(texts, convert_to_numpy=True))
            # use cosine metric (via normalized vectors) or metric='cosine'
            self.index = NearestNeighbors(n_neighbors=min(10, len(texts)), metric="cosine")
            self.index.fit(self.embeddings)
        except Exception as e:
            self.embedder_error = f"Could not build index: {str(e)}"
            self.embeddings = None
            self.index = None

    def add_document(self, doc_id: int, text: str):
        """Add a single document to the in-memory index (rebuilds index).

        Not optimized for frequent updates — okay for small datasets.
        """
        self.ids.append(doc_id)
        self.texts.append(text)
        self.build_index(self.texts, self.ids)

    def search(self, query: str, k: int = 5) -> List[Tuple[int, str, float]]:
        """Return top-k (id, text, score) for the query.
        
        If embedder/index unavailable, return empty list (no retrieval).
        """
        if self.index is None or self.embeddings is None or self.embedder is None:
            return []
        
        try:
            q_vec = self.embedder.encode([query], convert_to_numpy=True)
            distances, idxs = self.index.kneighbors(q_vec, n_neighbors=min(k, len(self.texts)))
            results = []
            for dist, idx in zip(distances[0], idxs[0]):
                results.append((self.ids[idx], self.texts[idx], float(dist)))
            return results
        except Exception as e:
            self.embedder_error = f"Search error: {str(e)}"
            return []

    def answer_query(self, query: str, top_k: int = 5) -> Tuple[str, List[str]]:
        """Retrieve top-k, assemble context and call OpenAI to produce an answer.

        Returns (answer_text, evidence_texts).
        If embedder or OpenAI key unavailable, returns a helpful message.
        """
        # Check if embedder is available
        if self.embedder is None:
            msg = (
                "RAG embedder not available (network issue downloading SentenceTransformer model). "
                "Ensure internet access or use OpenAI embeddings."
            )
            return msg, self.texts[:min(5, len(self.texts))]
        
        openai_api_key = os.getenv("OPENAI_API_KEY")
        if openai_api_key is None:
            # Fail gracefully: return a helpful message instead of raising.
            # This prevents the Streamlit app from crashing and lets the UI
            # show the retrieval evidence while the developer/user sets the key.
            warning = (
                "OPENAI_API_KEY environment variable is not set. "
                "Set it to enable LLM responses (e.g. `setx OPENAI_API_KEY \\\"<key>\\\"`)."
            )
            hits = self.search(query, k=top_k)
            contexts = [h[1] for h in hits]
            return warning, contexts
        openai.api_key = openai_api_key

        hits = self.search(query, k=top_k)
        contexts = [h[1] for h in hits]

        # Build a simple system + user prompt
        system = (
            "You are an assistant that answers questions using provided medical dataset context."
            " When asked for numbers, compute them from the data summaries provided."
        )

        context_block = "\n\n".join([f"Record {i+1}: {c}" for i, c in enumerate(contexts)])
        user_prompt = f"Question: {query}\n\nContext:\n{context_block}\n\nProvide a short answer, then list which records (by number) were used as evidence."

        # Call OpenAI ChatCompletion (chat-based summarization)
        resp = openai.ChatCompletion.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=400,
            temperature=0.0,
        )

        answer_text = resp["choices"][0]["message"]["content"].strip()

        return answer_text, contexts
