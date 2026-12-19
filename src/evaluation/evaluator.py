"""RAG, contextual discovery, abstention, and citation evaluation across dataset splits."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from src.evidence.correlator import ContextualEvidenceEngine
from src.rag.generator import ForensicRAGGenerator
from src.retrieval.retriever import ForensicRetriever
from src.utils.config import DEFAULT_TOP_K, ML_SPLITS_DIR


@dataclass
class QuestionEvalResult:
    """Per-question evaluation trace and computed metrics."""

    question_id: str
    category: str
    question: str
    expected_answer: str
    expected_doc_ids: List[str]
    expected_abstention: bool
    retrieved_doc_ids: List[str]
    doc_recall: float
    mrr: float
    top_score: float
    contradiction_detected: bool
    predicted_abstained: Optional[bool] = None
    generated_answer: Optional[str] = None
    cited_doc_ids: List[str] = field(default_factory=list)
    citation_precision: Optional[float] = None
    answer_similarity: Optional[float] = None
    answer_token_f1: Optional[float] = None
    error: Optional[str] = None


@dataclass
class EvaluationReport:
    """Aggregated evaluation metrics across a chosen split."""

    split_name: str
    num_questions: int
    top_k: int
    used_llm: bool
    retrieval_doc_recall: float
    retrieval_hit_rate: float
    retrieval_mrr: float
    mean_top_score: float
    contradiction_detection_rate: Optional[float]
    abstention_precision: Optional[float] = None
    abstention_recall: Optional[float] = None
    abstention_f1: Optional[float] = None
    citation_precision: Optional[float] = None
    mean_answer_similarity: Optional[float] = None
    mean_answer_token_f1: Optional[float] = None
    results: List[QuestionEvalResult] = field(default_factory=list)
    category_breakdown: Dict[str, Dict[str, float]] = field(default_factory=dict)


def load_split_manifest(splits_dir: Path = ML_SPLITS_DIR) -> Dict[str, object]:
    manifest_path = splits_dir / "split_manifest.json"
    if not manifest_path.is_file():
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def load_split_questions(
    split_name: str,
    splits_dir: Path = ML_SPLITS_DIR,
) -> List[Dict[str, object]]:
    valid = {"train", "validation", "test"}
    if split_name not in valid:
        raise ValueError(f"Unsupported split '{split_name}'. Expected one of {sorted(valid)}.")
    path = splits_dir / f"{split_name}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _token_f1(pred: str, ref: str) -> float:
    p_toks = re.findall(r"[a-z0-9-]+", pred.lower())
    r_toks = re.findall(r"[a-z0-9-]+", ref.lower())
    if not p_toks or not r_toks:
        return 0.0
    p_counts: Dict[str, int] = {}
    for t in p_toks:
        p_counts[t] = p_counts.get(t, 0) + 1
    common = 0
    for t in r_toks:
        if p_counts.get(t, 0) > 0:
            common += 1
            p_counts[t] -= 1
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(r_toks)
    return 2 * prec * rec / (prec + rec)


class ForensicEvaluator:
    """Evaluates retrieval, contradiction detection, abstention, citations, and answers."""

    def __init__(
        self,
        retriever: ForensicRetriever,
        evidence_engine: ContextualEvidenceEngine,
        generator: Optional[ForensicRAGGenerator] = None,
    ) -> None:
        self.retriever = retriever
        self.evidence_engine = evidence_engine
        self.generator = generator

    def evaluate_split(
        self,
        split_name: str,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = 0.15,
        run_llm: bool = False,
        max_questions: Optional[int] = None,
        splits_dir: Path = ML_SPLITS_DIR,
    ) -> EvaluationReport:
        questions = load_split_questions(split_name, splits_dir=splits_dir)
        if max_questions is not None and max_questions > 0:
            questions = questions[:max_questions]

        results: List[QuestionEvalResult] = []
        embedder = self.retriever.vector_store.embedder

        for item in questions:
            qid = str(item["question_id"])
            category = str(item["category"])
            q_text = str(item["question"])
            expected_ans = str(item["expected_answer"])
            expected_docs = [str(d).upper() for d in item.get("supporting_document_ids", [])]
            expected_abstain = bool(item.get("expected_abstention", False))

            hits = self.retriever.retrieve(
                q_text,
                top_k=top_k,
                min_score=min_score,
                deduplicate_by_doc=True,
            )
            retrieved_ids = [h.document_id.upper() for h in hits]
            top_score = hits[0].score if hits else 0.0

            if expected_docs:
                matched = set(expected_docs) & set(retrieved_ids)
                doc_recall = len(matched) / len(expected_docs)
                mrr = 0.0
                for rank, rid in enumerate(retrieved_ids, start=1):
                    if rid in expected_docs:
                        mrr = 1.0 / rank
                        break
            else:
                doc_recall = 1.0
                mrr = 1.0

            discovery = self.evidence_engine.analyze(q_text, hits)
            has_contradiction = bool(discovery.by_label("Potential Contradiction"))

            res = QuestionEvalResult(
                question_id=qid,
                category=category,
                question=q_text,
                expected_answer=expected_ans,
                expected_doc_ids=expected_docs,
                expected_abstention=expected_abstain,
                retrieved_doc_ids=retrieved_ids,
                doc_recall=round(doc_recall, 4),
                mrr=round(mrr, 4),
                top_score=round(top_score, 4),
                contradiction_detected=has_contradiction,
            )

            if run_llm and self.generator is not None:
                rag_out = self.generator.generate_answer(q_text, hits)
                res.predicted_abstained = rag_out.abstained
                res.generated_answer = rag_out.answer
                res.error = rag_out.error
                cited = [c.document_id.upper() for c in rag_out.verified_citations]
                res.cited_doc_ids = cited
                total_cited = len(cited) + len(rag_out.unverified_citations)
                if total_cited > 0:
                    res.citation_precision = round(len(cited) / total_cited, 4)
                elif rag_out.abstained:
                    res.citation_precision = 1.0
                else:
                    res.citation_precision = 0.0

                if rag_out.answer:
                    vecs = embedder.encode_texts([rag_out.answer, expected_ans])
                    res.answer_similarity = round(float(np.dot(vecs[0], vecs[1])), 4)
                    res.answer_token_f1 = round(_token_f1(rag_out.answer, expected_ans), 4)

            results.append(res)

        n = max(1, len(results))
        mean_recall = sum(r.doc_recall for r in results) / n
        hit_rate = sum(1 for r in results if r.doc_recall > 0) / n
        mean_mrr = sum(r.mrr for r in results) / n
        mean_top = sum(r.top_score for r in results) / n

        contra_items = [r for r in results if r.category == "contradiction"]
        contra_rate = (
            sum(1 for r in contra_items if r.contradiction_detected) / len(contra_items)
            if contra_items
            else None
        )

        # Abstention & LLM metrics
        abs_prec = abs_rec = abs_f1 = cit_prec = mean_sim = mean_f1 = None
        if run_llm and any(r.predicted_abstained is not None for r in results):
            tp = sum(1 for r in results if r.predicted_abstained and r.expected_abstention)
            fp = sum(1 for r in results if r.predicted_abstained and not r.expected_abstention)
            fn = sum(1 for r in results if r.predicted_abstained is False and r.expected_abstention)
            abs_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            abs_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            abs_f1 = (
                2 * abs_prec * abs_rec / (abs_prec + abs_rec)
                if (abs_prec + abs_rec) > 0
                else 0.0
            )
            cits = [r.citation_precision for r in results if r.citation_precision is not None]
            sims = [r.answer_similarity for r in results if r.answer_similarity is not None]
            f1s = [r.answer_token_f1 for r in results if r.answer_token_f1 is not None]
            cit_prec = sum(cits) / len(cits) if cits else None
            mean_sim = sum(sims) / len(sims) if sims else None
            mean_f1 = sum(f1s) / len(f1s) if f1s else None

        # Category breakdown
        breakdown: Dict[str, Dict[str, float]] = {}
        categories = sorted({r.category for r in results})
        for cat in categories:
            sub = [r for r in results if r.category == cat]
            breakdown[cat] = {
                "count": float(len(sub)),
                "doc_recall": round(sum(r.doc_recall for r in sub) / len(sub), 4),
                "mrr": round(sum(r.mrr for r in sub) / len(sub), 4),
            }

        return EvaluationReport(
            split_name=split_name,
            num_questions=len(results),
            top_k=top_k,
            used_llm=run_llm,
            retrieval_doc_recall=round(mean_recall, 4),
            retrieval_hit_rate=round(hit_rate, 4),
            retrieval_mrr=round(mean_mrr, 4),
            mean_top_score=round(mean_top, 4),
            contradiction_detection_rate=round(contra_rate, 4) if contra_rate is not None else None,
            abstention_precision=round(abs_prec, 4) if abs_prec is not None else None,
            abstention_recall=round(abs_rec, 4) if abs_rec is not None else None,
            abstention_f1=round(abs_f1, 4) if abs_f1 is not None else None,
            citation_precision=round(cit_prec, 4) if cit_prec is not None else None,
            mean_answer_similarity=round(mean_sim, 4) if mean_sim is not None else None,
            mean_answer_token_f1=round(mean_f1, 4) if mean_f1 is not None else None,
            results=results,
            category_breakdown=breakdown,
        )
