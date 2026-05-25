"""
markdown_classifier.py
=======================
A rule-based classifier that evaluates the quality of a flavored Markdown
document produced by the gem, based on 7 structural KPIs.

Usage
-----
    from markdown_classifier import MarkdownClassifier

    with open("output.md") as f:
        markdown_text = f.read()

    clf = MarkdownClassifier(markdown_text)
    report = clf.evaluate()
    print(report)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict


# ---------------------------------------------------------------------------
# KPI weights (must sum to 1.0)
# ---------------------------------------------------------------------------
KPI_WEIGHTS: Dict[str, float] = {
    "heading_density":        0.20,
    "section_length_balance": 0.20,
    "bullet_list_usage":      0.15,
    "avg_sentence_length":    0.15,
    "paragraph_length":       0.12,
    "code_block_coverage":    0.10,
    "table_coverage":         0.08,
}

assert abs(sum(KPI_WEIGHTS.values()) - 1.0) < 1e-9, "Weights must sum to 1.0"


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------
@dataclass
class KPIResult:
    name: str
    score: float          # 0–100
    weight: float         # contribution to overall score
    details: dict = field(default_factory=dict)

    @property
    def weighted_score(self) -> float:
        return self.score * self.weight

    def __repr__(self) -> str:
        return (
            f"{self.name:<28} score={self.score:6.1f}%  "
            f"weight={self.weight*100:.0f}%  "
            f"weighted={self.weighted_score:6.2f}"
        )


@dataclass
class ClassificationReport:
    kpi_results: Dict[str, KPIResult]
    overall_score: float

    def __str__(self) -> str:
        lines = [
            "=" * 60,
            "  MARKDOWN QUALITY CLASSIFICATION REPORT",
            "=" * 60,
        ]
        for r in self.kpi_results.values():
            lines.append(str(r))
        lines.append("-" * 60)
        lines.append(f"  OVERALL SCORE : {self.overall_score:.1f} / 100")
        lines.append("=" * 60)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "kpis": {
                name: {
                    "score": round(r.score, 2),
                    "weight": r.weight,
                    "weighted_score": round(r.weighted_score, 2),
                    "details": r.details,
                }
                for name, r in self.kpi_results.items()
            },
            "overall_score": round(self.overall_score, 2),
        }


# ---------------------------------------------------------------------------
# Main classifier
# ---------------------------------------------------------------------------
class MarkdownClassifier:
    """
    Evaluates a Markdown string against 7 structural KPIs and returns
    a ClassificationReport with individual scores and a weighted overall score.

    Parameters
    ----------
    markdown : str
        The full text of the Markdown document to evaluate.
    weights : dict, optional
        Override the default KPI_WEIGHTS dictionary.
    """

    def __init__(self, markdown: str, weights: Dict[str, float] | None = None):
        self.markdown = markdown
        self.weights = weights or KPI_WEIGHTS
        self._sections: list[str] = []
        self._words: list[str] = []
        self._sentences: list[str] = []
        self._headings: list[str] = []
        self._paragraphs: list[str] = []
        self._parse()

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------
    def _parse(self) -> None:
        text = self.markdown

        # Strip code blocks before sentence/word counting to avoid skewing stats
        text_no_code = re.sub(r"```[\s\S]*?```", "", text)
        text_no_code = re.sub(r"`[^`\n]+`", "", text_no_code)

        # Headings (lines starting with #)
        self._headings = re.findall(r"^#{1,6}\s+.+", text, re.MULTILINE)

        # Words (from code-stripped text)
        self._words = re.findall(r"\b\w+\b", text_no_code)

        # Sentences (split on . ! ? followed by space or end)
        raw_sentences = re.split(r"(?<=[.!?])\s+", text_no_code.strip())
        self._sentences = [s.strip() for s in raw_sentences if len(s.strip()) > 3]

        # Sections: split on any heading line
        raw_sections = re.split(r"(?=^#{1,6}\s+)", text, flags=re.MULTILINE)
        self._sections = [s.strip() for s in raw_sections if s.strip()]

        # Paragraphs: non-empty blocks separated by blank lines
        blocks = re.split(r"\n{2,}", text_no_code)
        self._paragraphs = [
            b.strip() for b in blocks
            if b.strip()
            and not b.strip().startswith("#")
            and not b.strip().startswith("|")
            and not b.strip().startswith("-")
            and not b.strip().startswith("*")
            and not b.strip().startswith("1.")
        ]

    # ------------------------------------------------------------------
    # KPI 1 — Heading Density
    # ------------------------------------------------------------------
    def _kpi_heading_density(self) -> KPIResult:
        total_words = len(self._words)
        ideal = max(total_words / 200, 1)
        actual = len(self._headings)
        score = min(actual, ideal) / ideal * 100
        score = max(0.0, min(100.0, score))
        return KPIResult(
            name="Heading Density",
            score=score,
            weight=self.weights["heading_density"],
            details={"total_words": total_words, "actual_headings": actual, "ideal_headings": round(ideal, 1)},
        )

    # ------------------------------------------------------------------
    # KPI 2 — Bullet / List Usage
    # ------------------------------------------------------------------
    def _kpi_bullet_list_usage(self) -> KPIResult:
        total_sections = len(self._sections)
        if total_sections == 0:
            return KPIResult("Bullet/List Usage", 0.0, self.weights["bullet_list_usage"],
                             {"error": "no sections found"})

        bullet_pattern = re.compile(r"^\s*[-*+]\s+|^\s*\d+\.\s+", re.MULTILINE)
        sections_with_lists = sum(
            1 for s in self._sections if bullet_pattern.search(s)
        )
        score = sections_with_lists / total_sections * 100
        return KPIResult(
            name="Bullet/List Usage",
            score=score,
            weight=self.weights["bullet_list_usage"],
            details={"sections_with_lists": sections_with_lists, "total_sections": total_sections},
        )

    # ------------------------------------------------------------------
    # KPI 3 — Section Length Balance
    # ------------------------------------------------------------------
    def _kpi_section_length_balance(self) -> KPIResult:
        total_sections = len(self._sections)
        if total_sections == 0:
            return KPIResult("Section Length Balance", 0.0, self.weights["section_length_balance"],
                             {"error": "no sections found"})

        section_word_counts = [len(re.findall(r"\b\w+\b", s)) for s in self._sections]
        avg = sum(section_word_counts) / total_sections

        if avg == 0:
            return KPIResult("Section Length Balance", 100.0, self.weights["section_length_balance"],
                             {"avg_words_per_section": 0})

        # Average deviation across all sections
        avg_deviation = sum(abs(w - avg) / avg for w in section_word_counts) / total_sections
        score = max(0.0, 100.0 - avg_deviation * 100)
        return KPIResult(
            name="Section Length Balance",
            score=score,
            weight=self.weights["section_length_balance"],
            details={
                "total_sections": total_sections,
                "avg_words_per_section": round(avg, 1),
                "avg_deviation_pct": round(avg_deviation * 100, 1),
            },
        )

    # ------------------------------------------------------------------
    # KPI 4 — Paragraph Length  (target = 4 sentences per paragraph)
    # ------------------------------------------------------------------
    def _kpi_paragraph_length(self) -> KPIResult:
        if not self._paragraphs:
            return KPIResult("Paragraph Length", 100.0, self.weights["paragraph_length"],
                             {"note": "no prose paragraphs found"})

        TARGET = 4.0
        scores = []
        for p in self._paragraphs:
            sents = re.split(r"(?<=[.!?])\s+", p.strip())
            sents = [s for s in sents if len(s.strip()) > 3]
            n = len(sents)
            s = max(0.0, 100.0 - (abs(n - TARGET) / TARGET * 100))
            scores.append(s)

        avg_score = sum(scores) / len(scores)
        avg_sents = sum(
            len([s for s in re.split(r"(?<=[.!?])\s+", p.strip()) if len(s.strip()) > 3])
            for p in self._paragraphs
        ) / len(self._paragraphs)

        return KPIResult(
            name="Paragraph Length",
            score=avg_score,
            weight=self.weights["paragraph_length"],
            details={"avg_sentences_per_paragraph": round(avg_sents, 1), "target_sentences": TARGET,
                     "paragraphs_evaluated": len(self._paragraphs)},
        )

    # ------------------------------------------------------------------
    # KPI 5 — Code Block Coverage
    # ------------------------------------------------------------------
    def _kpi_code_block_coverage(self) -> KPIResult:
        total_sections = len(self._sections)
        if total_sections == 0:
            return KPIResult("Code Block Coverage", 0.0, self.weights["code_block_coverage"],
                             {"error": "no sections found"})

        code_pattern = re.compile(r"```[\s\S]*?```|`[^`\n]+`")
        sections_with_code = sum(1 for s in self._sections if code_pattern.search(s))
        score = sections_with_code / total_sections * 100
        return KPIResult(
            name="Code Block Coverage",
            score=score,
            weight=self.weights["code_block_coverage"],
            details={"sections_with_code": sections_with_code, "total_sections": total_sections},
        )

    # ------------------------------------------------------------------
    # KPI 6 — Table Coverage
    # ------------------------------------------------------------------
    def _kpi_table_coverage(self) -> KPIResult:
        total_sections = len(self._sections)
        if total_sections == 0:
            return KPIResult("Table Coverage", 0.0, self.weights["table_coverage"],
                             {"error": "no sections found"})

        table_pattern = re.compile(r"^\|.+\|", re.MULTILINE)
        sections_with_tables = sum(1 for s in self._sections if table_pattern.search(s))
        score = sections_with_tables / total_sections * 100
        return KPIResult(
            name="Table Coverage",
            score=score,
            weight=self.weights["table_coverage"],
            details={"sections_with_tables": sections_with_tables, "total_sections": total_sections},
        )

    # ------------------------------------------------------------------
    # KPI 7 — Average Sentence Length  (target = 15 words)
    # ------------------------------------------------------------------
    def _kpi_avg_sentence_length(self) -> KPIResult:
        if not self._sentences:
            return KPIResult("Avg Sentence Length", 100.0, self.weights["avg_sentence_length"],
                             {"note": "no sentences found"})

        TARGET = 15.0
        word_counts = [len(re.findall(r"\b\w+\b", s)) for s in self._sentences]
        avg = sum(word_counts) / len(word_counts)
        score = max(0.0, 100.0 - (abs(avg - TARGET) / TARGET * 100))
        return KPIResult(
            name="Avg Sentence Length",
            score=score,
            weight=self.weights["avg_sentence_length"],
            details={"avg_words_per_sentence": round(avg, 1), "target_words": TARGET,
                     "total_sentences": len(self._sentences)},
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def evaluate(self) -> ClassificationReport:
        """
        Run all 7 KPIs and return a ClassificationReport.
        """
        results: Dict[str, KPIResult] = {}

        kpi_methods = [
            ("heading_density",        self._kpi_heading_density),
            ("bullet_list_usage",      self._kpi_bullet_list_usage),
            ("section_length_balance", self._kpi_section_length_balance),
            ("paragraph_length",       self._kpi_paragraph_length),
            ("code_block_coverage",    self._kpi_code_block_coverage),
            ("table_coverage",         self._kpi_table_coverage),
            ("avg_sentence_length",    self._kpi_avg_sentence_length),
        ]

        for key, method in kpi_methods:
            results[key] = method()

        overall = sum(r.weighted_score for r in results.values())
        overall = max(0.0, min(100.0, overall))

        return ClassificationReport(kpi_results=results, overall_score=overall)
