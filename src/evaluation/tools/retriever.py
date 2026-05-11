"""
Retriever tool — embedding-based lookup against the factual evidence corpus.
Lets the eval agent fetch grounding passages to verify factual claims in
model outputs.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


class RetrieverTool:
    name = "retriever"
    description = (
        "Retrieve top-k most relevant passages from the factual evidence corpus "
        "given a natural-language query. Use to verify factual claims."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "top_k": {"type": "integer", "default": 3},
        },
        "required": ["query"],
    }

    def __init__(
        self,
        corpus_path: str = "data/processed/factual_corpus.jsonl",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        try:
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer(embedding_model)
        except Exception as e:
            print(f"[retriever] WARN: encoder unavailable ({e}); falling back to substring match")
            self.encoder = None

        self.texts: List[str] = []
        p = Path(corpus_path)
        if p.exists():
            with open(p, "r") as f:
                for line in f:
                    rec = json.loads(line)
                    self.texts.append(rec["text"])

        if self.encoder is not None and self.texts:
            self.embs = self.encoder.encode(
                self.texts, normalize_embeddings=True, show_progress_bar=False
            )
        else:
            self.embs = None

    def __call__(
        self,
        query: str,
        top_k: int = 3,
        **_: dict,
    ) -> Dict[str, Any]:
        if not self.texts:
            return {"ok": False, "error": "empty corpus", "results": []}

        if self.encoder is not None and self.embs is not None:
            q = self.encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)
            sims = (self.embs @ q.T).flatten()
            idx = np.argsort(-sims)[:top_k]
            results = [
                {"text": self.texts[i], "score": float(sims[i])} for i in idx
            ]
        else:
            # Fallback: substring scoring
            ql = query.lower()
            scored = [(t, sum(w in t.lower() for w in ql.split())) for t in self.texts]
            scored.sort(key=lambda x: -x[1])
            results = [{"text": t, "score": float(s)} for t, s in scored[:top_k]]

        return {"ok": True, "results": results, "query": query}
