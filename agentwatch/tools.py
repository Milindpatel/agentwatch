"""The research agent's tools: a small offline notes corpus and a safe calculator.

The corpus ships with the package so the agent, the tests and the load run work
without network access. Search is plain BM25 over title and body.
"""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CORPUS_DIR = Path(__file__).parent / "corpus"
_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "so",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "which",
        "why",
        "with",
        "you",
        "your",
        "should",
    }
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


@dataclass(frozen=True)
class Note:
    id: str
    title: str
    topic: str
    body: str


def load_corpus(directory: Path = CORPUS_DIR) -> list[Note]:
    notes = []
    for path in sorted(directory.glob("*.md")):
        header, _, body = path.read_text(encoding="utf-8").partition("\n---\n")
        meta = dict(line.split(": ", 1) for line in header.splitlines() if ": " in line)
        notes.append(Note(meta["id"], meta["title"], meta["topic"], body.strip()))
    return notes


class NoteIndex:
    """BM25 index over the notes (k1=1.2, b=0.75)."""

    def __init__(self, notes: list[Note]):
        self.notes = {n.id: n for n in notes}
        self._docs = {n.id: Counter(tokenize(f"{n.title} {n.title} {n.body}")) for n in notes}
        self._lengths = {nid: sum(c.values()) for nid, c in self._docs.items()}
        self._avg_len = sum(self._lengths.values()) / max(len(self._lengths), 1)
        df: Counter[str] = Counter()
        for counts in self._docs.values():
            df.update(counts.keys())
        n = len(notes)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.topics = sorted({n.topic for n in notes})

    def search(self, query: str, k: int = 3) -> list[tuple[Note, float]]:
        terms = tokenize(query)
        scored = []
        for nid, counts in self._docs.items():
            score = 0.0
            norm = 1.2 * (0.25 + 0.75 * self._lengths[nid] / self._avg_len)
            for t in terms:
                tf = counts.get(t, 0)
                if tf:
                    score += self._idf[t] * tf * 2.2 / (tf + norm)
            if score > 0:
                scored.append((self.notes[nid], score))
        scored.sort(key=lambda pair: (-pair[1], pair[0].id))
        return scored[:k]

    def topic_of(self, question: str) -> str:
        """Label a question with a topic, used for drift tracking.

        Arithmetic goes to "math"; otherwise the topic whose notes match best;
        "other" when nothing matches.
        """
        if find_expression(question):
            return "math"
        hits = self.search(question, k=len(self.notes))
        if not hits:
            return "other"
        totals: Counter[str] = Counter()
        for note, score in hits:
            totals[note.topic] += score
        return max(sorted(totals), key=lambda t: totals[t])


class ToolError(Exception):
    """A tool failed; the message goes back to the model as an error result."""


_EXPR = re.compile(r"[\d.]+(?:\s*[-+*/%^]\s*\(?\s*[\d.]+\s*\)?)+")
_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def find_expression(text: str) -> str | None:
    match = _EXPR.search(text)
    return match.group(0).strip() if match else None


def calculate(expression: str) -> float:
    """Evaluate + - * / % ** and parentheses on numbers. Nothing else is allowed."""
    if len(expression) > 200:
        raise ToolError("expression too long")
    try:
        tree = ast.parse(expression.replace("^", "**"), mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"not an arithmetic expression: {expression!r}") from exc

    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = walk(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 64:
                raise ToolError("exponent too large")
            try:
                return float(_BINOPS[type(node.op)](left, right))
            except ZeroDivisionError as exc:
                raise ToolError("division by zero") from exc
        raise ToolError(f"unsupported syntax: {type(node).__name__}")

    return walk(tree)


TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "search_notes",
        "description": (
            "Search the engineering notes. Returns up to `limit` matches, each with an id, "
            "title, topic and a short snippet. Use read_note to get the full text before answering."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keywords to search for."},
                "limit": {"type": "integer", "description": "How many matches, 1 to 5."},
            },
            "required": ["query", "limit"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "read_note",
        "description": "Read one note in full by its id, as returned by search_notes.",
        "input_schema": {
            "type": "object",
            "properties": {"note_id": {"type": "string"}},
            "required": ["note_id"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression with + - * / % ** and parentheses.",
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


class Toolbox:
    def __init__(self, index: NoteIndex):
        self.index = index

    @property
    def specs(self) -> list[dict[str, Any]]:
        return TOOL_SPECS

    def run(self, name: str, tool_input: dict[str, Any]) -> str:
        if name == "search_notes":
            limit = max(1, min(int(tool_input.get("limit") or 3), 5))
            hits = self.index.search(str(tool_input.get("query", "")), k=limit)
            return json.dumps(
                [
                    {
                        "id": n.id,
                        "title": n.title,
                        "topic": n.topic,
                        "snippet": n.body[:160],
                        "score": round(s, 3),
                    }
                    for n, s in hits
                ]
            )
        if name == "read_note":
            note = self.index.notes.get(str(tool_input.get("note_id", "")))
            if note is None:
                raise ToolError(f"no note with id {tool_input.get('note_id')!r}")
            return f"{note.id}: {note.title}\n\n{note.body}"
        if name == "calculator":
            value = calculate(str(tool_input.get("expression", "")))
            return f"{value:g}"
        raise ToolError(f"unknown tool {name!r}")
