import re
from typing import List, Tuple, Dict, Any
from rank_bm25 import BM25Okapi
import numpy as np

# Simple tokenizer and sentence splitter for BM25
WORD_RE = re.compile(r"\w+|[^\w\s]")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def simple_tokenize(text: str) -> List[str]:
    text = text.lower()
    return WORD_RE.findall(text)


def simple_sentences(text: str) -> List[str]:
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    # fallback if no punctuation
    if len(parts) <= 1:
        return [text.strip()] if text.strip() else []
    return [p.strip() for p in parts if p.strip()]


class BM25CorpusIndex:
    """
    Lightweight BM25 index over a list of context strings.
    """
    def __init__(self, contexts: List[str]):
        self.contexts = contexts
        self.tokenized = [simple_tokenize(c) for c in contexts]
        self.bm25 = BM25Okapi(self.tokenized) if self.tokenized else None

    def retrieve(self, query: str, k: int = 3) -> List[Tuple[int, str, float]]:
        if not self.bm25 or not query:
            return []
        tokens = simple_tokenize(query)
        scores = self.bm25.get_scores(tokens)
        idxs = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(i, self.contexts[i], float(scores[i])) for i in idxs]


def extract_contexts_from_record(rec: Dict[str, Any], max_sentences: int = 5) -> List[str]:
    """
    Build candidate contexts from a record using justification and evidence.
    """
    contexts: List[str] = []
    just = rec.get("justification") or rec.get("context") or ""
    evid = rec.get("evidence") or ""

    for block in [just, evid]:
        if isinstance(block, str):
            contexts.extend(simple_sentences(block))
        elif isinstance(block, list):
            # evidence could be a list of strings
            for item in block:
                if isinstance(item, str):
                    contexts.extend(simple_sentences(item))
                elif isinstance(item, dict):
                    # handle dict with 'text'
                    t = item.get('text')
                    if isinstance(t, str):
                        contexts.extend(simple_sentences(t))

    # de-duplicate and limit
    uniq = []
    seen = set()
    for c in contexts:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
        if len(uniq) >= max_sentences:
            break
    return uniq


def ground_truth_explanation_text(rec: Dict[str, Any]) -> str:
    """
    Combine evidence/justification into a single reference text for ROUGE.
    """
    parts: List[str] = []
    just = rec.get("justification") or rec.get("context") or ""
    evid = rec.get("evidence") or ""
    if isinstance(just, str):
        parts.append(just)
    if isinstance(evid, str):
        parts.append(evid)
    elif isinstance(evid, list):
        for item in evid:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                t = item.get('text')
                if isinstance(t, str):
                    parts.append(t)
    return "\n".join([p for p in parts if p])


def normalize_label(label: str) -> str:
    if not label:
        return "nei"
    l = label.strip().lower()
    if l in {"support", "true", "supported", "entailment"}:
        return "support"
    if l in {"refute", "false", "refuted", "contradiction"}:
        return "refute"
    return "nei"


def label_to_nli(label: str) -> int:
    # Cross-encoder NLI label mapping: 0=contradiction, 1=neutral, 2=entailment per sbert convention
    lab = normalize_label(label)
    if lab == "support":
        return 2
    if lab == "refute":
        return 0
    return 1


def nli_to_label(idx: int) -> str:
    if idx == 2:
        return "support"
    if idx == 0:
        return "refute"
    return "nei"


def build_corpus(records: List[Dict[str, Any]]) -> List[str]:
    corpus: List[str] = []
    for r in records:
        corpus.extend(extract_contexts_from_record(r, max_sentences=5))
    # de-duplicate
    uniq, seen = [], set()
    for c in corpus:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def aggregate_logits_vec(logits_list: List[np.ndarray]) -> np.ndarray:
    """Aggregate a list of (3,) logits across contexts into a single (3,) vector."""
    if not logits_list:
        return np.array([0.0, 1.0, 0.0], dtype=float)  # neutral default
    agg = np.max(np.stack(logits_list, axis=0), axis=0)
    return agg
