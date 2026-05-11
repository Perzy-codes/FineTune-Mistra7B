"""
Factual-grounding reward.

Verifies model output against a corpus of ground-truth evidence using
embedding similarity. Treats the reference + retrieved-top-k passages
as authoritative evidence; rewards completions whose embedded
representation aligns with that evidence above a threshold.

Verifiable: deterministic given a frozen embedding model and fixed
evidence corpus. No judge LLM involved.
"""

import json
from pathlib import Path
from typing import List, Optional

import numpy as np


class FactualReward:
    """
    Stateful reward — loads embedding model and evidence corpus once,
    then scores completions against retrieved evidence.
    """

    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        evidence_corpus: str = "data/processed/factual_corpus.jsonl",
        retrieval_top_k: int = 5,
        similarity_threshold: float = 0.72,
    ):
        from sentence_transformers import SentenceTransformer

        self.top_k = retrieval_top_k
        self.threshold = similarity_threshold
        self.encoder = SentenceTransformer(embedding_model)

        corpus_path = Path(evidence_corpus)
        self.corpus_texts: List[str] = []
        if corpus_path.exists():
            with open(corpus_path, "r") as f:
                for line in f:
                    rec = json.loads(line)
                    self.corpus_texts.append(rec["text"])
        else:
            print(f"[factual_reward] WARN: corpus not found at {corpus_path}; "
                  "reward will fall back to reference-only similarity")

        if self.corpus_texts:
            self.corpus_emb = self.encoder.encode(
                self.corpus_texts, normalize_embeddings=True, show_progress_bar=False
            )
        else:
            self.corpus_emb = None

    def _retrieve(self, query_emb: np.ndarray) -> np.ndarray:
        """Return top-k most similar corpus embeddings."""
        if self.corpus_emb is None or len(self.corpus_emb) == 0:
            return np.empty((0, query_emb.shape[-1]))
        sims = self.corpus_emb @ query_emb.T  # (corpus, 1)
        sims = sims.flatten()
        top_idx = np.argsort(-sims)[: self.top_k]
        return self.corpus_emb[top_idx]

    def score(self, completion: str, reference: Optional[str] = None) -> float:
        """
        Score a single completion against the evidence corpus + optional reference.

        Returns reward in [0.0, 1.0]:
            - mean cosine similarity between completion and top-k retrieved evidence
            - reference is appended to retrieval set if provided
        """
        comp_emb = self.encoder.encode(
            [completion], normalize_embeddings=True, show_progress_bar=False
        )

        retrieved = self._retrieve(comp_emb)
        if reference:
            ref_emb = self.encoder.encode(
                [reference], normalize_embeddings=True, show_progress_bar=False
            )
            retrieved = np.vstack([retrieved, ref_emb]) if retrieved.size else ref_emb

        if retrieved.size == 0:
            return 0.5  # neutral when no evidence available

        sims = (retrieved @ comp_emb.T).flatten()
        mean_sim = float(np.mean(sims))

        # Linear remap: threshold -> 0.5, 1.0 -> 1.0, 0 -> 0
        if mean_sim >= self.threshold:
            return 0.5 + 0.5 * (mean_sim - self.threshold) / (1.0 - self.threshold + 1e-9)
        return 0.5 * (mean_sim / self.threshold)

    def batch_score(
        self,
        completions: List[str],
        references: Optional[List[str]] = None,
    ) -> List[float]:
        refs = references if references else [None] * len(completions)
        return [self.score(c, r) for c, r in zip(completions, refs)]
