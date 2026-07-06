"""
comparator.py

Core scoring logic for comparing two LLM responses to the same prompt.

This module implements a rubric-based evaluation similar to the side-by-side
comparison tasks used in RLHF (Reinforcement Learning from Human Feedback)
data labeling. Each response is scored across multiple dimensions, and a
final verdict is produced with a written justification.

Rubric dimensions:
    - Length / Completeness: does the response seem sufficiently developed
      for the prompt, without being needlessly verbose?
    - Structure: does the response use clear organization (lists, paragraphs,
      code blocks) where appropriate?
    - Keyword Coverage: does the response address the key terms/intent of
      the prompt?
    - Readability: is the response reasonably easy to read?

This is a heuristic (rule-based) scorer designed to be transparent and
explainable -- exactly the kind of reasoning a human annotator is expected
to write when justifying a preference judgment.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import List, Dict


STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "in", "on", "to",
    "for", "and", "or", "with", "that", "this", "it", "as", "by", "be",
    "from", "at", "your", "you", "if", "so", "than", "then",
}


@dataclass
class ScoreBreakdown:
    length_score: float
    structure_score: float
    keyword_coverage_score: float
    readability_score: float

    @property
    def total(self) -> float:
        # Weighted average -- keyword coverage and length matter most
        # for judging whether a response actually answers the prompt.
        weights = {
            "length_score": 0.25,
            "structure_score": 0.20,
            "keyword_coverage_score": 0.35,
            "readability_score": 0.20,
        }
        return round(
            self.length_score * weights["length_score"]
            + self.structure_score * weights["structure_score"]
            + self.keyword_coverage_score * weights["keyword_coverage_score"]
            + self.readability_score * weights["readability_score"],
            2,
        )


@dataclass
class ComparisonResult:
    prompt: str
    response_a: str
    response_b: str
    score_a: ScoreBreakdown
    score_b: ScoreBreakdown
    winner: str
    justification: str

    def to_dict(self) -> Dict:
        return {
            "prompt": self.prompt,
            "response_a": self.response_a,
            "response_b": self.response_b,
            "score_a": self.score_a.total,
            "score_b": self.score_b.total,
            "score_a_breakdown": self.score_a.__dict__,
            "score_b_breakdown": self.score_b.__dict__,
            "winner": self.winner,
            "justification": self.justification,
        }


def _tokenize(text: str) -> List[str]:
    words = re.findall(r"[a-zA-Z']+", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 2]


def _length_score(text: str) -> float:
    """Reward responses that are substantive but not bloated.

    Very short (<15 words) responses are penalized for likely being
    incomplete. Extremely long responses (>250 words) are mildly
    penalized for potential verbosity, unless they're code (which is
    allowed more length).
    """
    word_count = len(text.split())
    if word_count < 15:
        return 3.0
    if word_count <= 150:
        return 10.0
    if word_count <= 250:
        return 8.5
    return 7.0


def _structure_score(text: str) -> float:
    """Reward clear structure: numbered/bulleted lists, code blocks,
    or multiple well-formed sentences."""
    score = 5.0
    if re.search(r"(^|\n)\s*(\d+\.|[-*])\s+", text):
        score += 2.5
    if "def " in text or "```" in text or re.search(r"\n\s{4}", text):
        score += 1.5
    sentence_count = len(re.findall(r"[.!?]", text))
    if sentence_count >= 3:
        score += 1.0
    return min(score, 10.0)


def _keyword_coverage_score(prompt: str, text: str) -> float:
    """Measure how many of the prompt's key terms appear in the response."""
    prompt_keywords = set(_tokenize(prompt))
    if not prompt_keywords:
        return 5.0
    response_words = set(_tokenize(text))
    overlap = prompt_keywords & response_words
    coverage_ratio = len(overlap) / len(prompt_keywords)
    return round(min(coverage_ratio * 10, 10.0), 2)


def _readability_score(text: str) -> float:
    """A lightweight readability proxy based on average sentence length.

    This avoids adding an external dependency (like textstat) so the
    project has zero heavyweight dependencies -- shorter average sentence
    length is treated as more readable, up to a point.
    """
    sentences = re.split(r"[.!?]+", text)
    sentences = [s for s in sentences if s.strip()]
    if not sentences:
        return 5.0
    avg_len = sum(len(s.split()) for s in sentences) / len(sentences)
    if avg_len <= 20:
        return 10.0
    if avg_len <= 30:
        return 8.0
    if avg_len <= 40:
        return 6.0
    return 4.0


def score_response(prompt: str, response: str) -> ScoreBreakdown:
    return ScoreBreakdown(
        length_score=_length_score(response),
        structure_score=_structure_score(response),
        keyword_coverage_score=_keyword_coverage_score(prompt, response),
        readability_score=_readability_score(response),
    )


def _build_justification(
    score_a: ScoreBreakdown, score_b: ScoreBreakdown, winner: str
) -> str:
    diff = round(abs(score_a.total - score_b.total), 2)
    reasons = []

    if score_a.keyword_coverage_score != score_b.keyword_coverage_score:
        better = "A" if score_a.keyword_coverage_score > score_b.keyword_coverage_score else "B"
        reasons.append(f"Response {better} covers more of the prompt's key terms")

    if score_a.length_score != score_b.length_score:
        better = "A" if score_a.length_score > score_b.length_score else "B"
        reasons.append(f"Response {better} has more appropriate length/completeness")

    if score_a.structure_score != score_b.structure_score:
        better = "A" if score_a.structure_score > score_b.structure_score else "B"
        reasons.append(f"Response {better} is better structured")

    if score_a.readability_score != score_b.readability_score:
        better = "A" if score_a.readability_score > score_b.readability_score else "B"
        reasons.append(f"Response {better} is more readable")

    reason_text = "; ".join(reasons) if reasons else "Both responses scored similarly across all criteria"

    if diff < 0.5:
        return f"Close call (score difference: {diff}). {reason_text}."
    return f"{reason_text}. Overall score difference: {diff} points, favoring Response {winner}."


def compare(prompt: str, response_a: str, response_b: str) -> ComparisonResult:
    score_a = score_response(prompt, response_a)
    score_b = score_response(prompt, response_b)

    if score_a.total > score_b.total:
        winner = "A"
    elif score_b.total > score_a.total:
        winner = "B"
    else:
        winner = "Tie"

    justification = _build_justification(score_a, score_b, winner)

    return ComparisonResult(
        prompt=prompt,
        response_a=response_a,
        response_b=response_b,
        score_a=score_a,
        score_b=score_b,
        winner=winner,
        justification=justification,
    )


def compare_dataset(filepath: str) -> List[ComparisonResult]:
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = []
    for item in data:
        result = compare(item["prompt"], item["response_a"], item["response_b"])
        results.append(result)
    return results


if __name__ == "__main__":
    results = compare_dataset("sample_data.json")
    for r in results:
        print(f"\nPrompt: {r.prompt}")
        print(f"  Score A: {r.score_a.total} | Score B: {r.score_b.total}")
        print(f"  Winner: Response {r.winner}")
        print(f"  Justification: {r.justification}")
