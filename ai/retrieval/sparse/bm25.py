"""Transparent Okapi BM25 scorer with Robertson-IDF & per-term mathematical explanations."""

from collections import Counter
from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

from ai.retrieval.sparse.tokenizer import POLICY_CODE_RE, tokenize_lexical


@dataclass(frozen=True)
class BM25Config:
    k1: float = 1.5
    b: float = 0.75
    policy_id_boost: float = 1.5
    exact_phrase_boost: float = 0.35

    def validate(self) -> "BM25Config":
        if not (0.0 <= self.k1 <= 5.0):
            raise ValueError(f"BM25 k1 must be in [0.0, 5.0]; got {self.k1}.")
        if not (0.0 <= self.b <= 1.0):
            raise ValueError(f"BM25 b must be in [0.0, 1.0]; got {self.b}.")
        return self


class BM25Scorer:
    """
    Manual educational & deterministic Okapi BM25 implementation:
      IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
      score(D, Q) = sum_{t in Q} IDF(t) * (tf(t,D) * (k1 + 1)) / (tf(t,D) + k1 * (1 - b + b * |D| / avgdl))
    plus transparent exact policy-ID / phrase tie-breaker bonuses.
    """

    def __init__(self, config: Optional[BM25Config] = None) -> None:
        self.config = (config or BM25Config()).validate()
        self.documents: List[Dict[str, Any]] = []
        self.doc_tokens: List[List[str]] = []
        self.doc_tf: List[Dict[str, int]] = []
        self.doc_lengths: List[int] = []
        self.doc_freqs: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.avgdl: float = 0.0
        self.corpus_size: int = 0

    def fit(self, records: List[Dict[str, Any]]) -> "BM25Scorer":
        """Build BM25 postings, document frequencies & IDF tables from active SQLite chunk records."""
        self.documents = list(records)
        self.corpus_size = len(self.documents)
        self.doc_tokens = []
        self.doc_tf = []
        self.doc_lengths = []
        df_counter: Counter[str] = Counter()

        for rec in self.documents:
            # Index policy_id, section_heading, and authoritative chunk_text consistently
            full_text = " ".join(
                part
                for part in (
                    rec.get("policy_id") or "",
                    rec.get("policy_title") or "",
                    rec.get("section_heading") or "",
                    rec.get("chunk_text") or "",
                )
                if part
            )
            toks = tokenize_lexical(full_text)
            tf_map = dict(Counter(toks))
            self.doc_tokens.append(toks)
            self.doc_tf.append(tf_map)
            self.doc_lengths.append(len(toks))
            for unique_tok in tf_map.keys():
                df_counter[unique_tok] += 1

        self.doc_freqs = dict(df_counter)
        self.avgdl = (sum(self.doc_lengths) / self.corpus_size) if self.corpus_size > 0 else 0.0

        # Standard smoothed BM25 IDF ensuring strictly non-negative term weights
        n_docs = self.corpus_size
        self.idf = {
            term: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for term, df in self.doc_freqs.items()
        }
        return self

    def to_serializable(self) -> Dict[str, Any]:
        return {
            "config": asdict(self.config),
            "corpus_size": self.corpus_size,
            "avgdl": self.avgdl,
            "doc_freqs": self.doc_freqs,
            "idf": self.idf,
            "doc_lengths": self.doc_lengths,
            "doc_tf": self.doc_tf,
        }

    def load_precomputed(self, records: List[Dict[str, Any]], state: Dict[str, Any]) -> "BM25Scorer":
        self.documents = list(records)
        self.corpus_size = int(state["corpus_size"])
        self.avgdl = float(state["avgdl"])
        self.doc_freqs = dict(state["doc_freqs"])
        self.idf = dict(state["idf"])
        self.doc_lengths = list(state["doc_lengths"])
        self.doc_tf = list(state["doc_tf"])
        return self

    def score_document(
        self,
        doc_idx: int,
        query_terms: List[str],
        explicit_policy_ids: List[str],
        query_lower_clean: str,
    ) -> Tuple[float, Dict[str, Any]]:
        """Score one chunk index against tokenized query and return transparent math breakdown."""
        tf_map = self.doc_tf[doc_idx]
        dl = self.doc_lengths[doc_idx]
        avgdl = self.avgdl or 1.0
        k1 = self.config.k1
        b = self.config.b
        rec = self.documents[doc_idx]

        base_bm25 = 0.0
        matched_terms: List[Dict[str, Any]] = []
        seen_q = set()

        for term in query_terms:
            if term in seen_q:
                continue
            seen_q.add(term)
            tf = tf_map.get(term, 0)
            if tf <= 0:
                continue
            idf_val = self.idf.get(term, 0.0)
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            term_score = idf_val * ((tf * (k1 + 1.0)) / denom) if denom > 0 else 0.0
            base_bm25 += term_score
            matched_terms.append(
                {
                    "term": term,
                    "tf": tf,
                    "df": self.doc_freqs.get(term, 0),
                    "idf": round(idf_val, 4),
                    "term_score": round(term_score, 4),
                }
            )

        exact_bonus = 0.0
        doc_pid = (rec.get("policy_id") or "").lower()
        if doc_pid and doc_pid in explicit_policy_ids:
            exact_bonus += self.config.policy_id_boost

        chunk_low = (rec.get("chunk_text") or "").lower()
        # Reward short exact query-phrase containment (3+ word sequences) cleanly
        q_words = [w for w in query_lower_clean.split() if len(w) > 2]
        if len(q_words) >= 3:
            for start in range(len(q_words) - 2):
                phrase = " ".join(q_words[start : start + 3])
                if phrase in chunk_low:
                    exact_bonus += self.config.exact_phrase_boost
                    break

        total_score = base_bm25 + (exact_bonus if base_bm25 > 0 or doc_pid in explicit_policy_ids else 0.0)
        return round(total_score, 6), {
            "base_bm25_score": round(base_bm25, 6),
            "exact_signal_bonus": round(exact_bonus, 4),
            "doc_length_tokens": dl,
            "avgdl_tokens": round(avgdl, 2),
            "matched_terms": matched_terms,
        }

    def search(
        self,
        query: str,
        top_k: int = 10,
        candidate_indices: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        query_terms = tokenize_lexical(query)
        if not query_terms or self.corpus_size == 0:
            return []

        query_low = " ".join(query.lower().split())
        explicit_pids = [p.lower() for p in POLICY_CODE_RE.findall(query_low)]
        indices = candidate_indices if candidate_indices is not None else list(range(self.corpus_size))

        scored: List[Tuple[float, str, int, Dict[str, Any]]] = []
        for idx in indices:
            score, detail = self.score_document(idx, query_terms, explicit_pids, query_low)
            if score > 0.0:
                chunk_id = self.documents[idx]["chunk_id"]
                scored.append((score, chunk_id, idx, detail))

        # Deterministic descending BM25, tie-break cleanly on chunk_id ascending
        scored.sort(key=lambda item: (-item[0], item[1]))
        results: List[Dict[str, Any]] = []
        for rank, (score, _, idx, detail) in enumerate(scored[:top_k], start=1):
            rec = self.documents[idx]
            results.append(
                {
                    "rank": rank,
                    "bm25_score": score,
                    "score_breakdown": detail,
                    "record": rec,
                }
            )
        return results

