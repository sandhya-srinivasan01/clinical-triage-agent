from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from src.config import SETTINGS


@dataclass(frozen=True)
class PolicyChunk:
    policy_id: str
    source_file: str
    text: str
    score: float = 0.0


def _tokenize(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9_]+", text.lower()) if len(tok) > 2}


def load_policy_chunks(policies_dir: Path | None = None) -> list[PolicyChunk]:
    """Load policy Markdown files and split into paragraph/bullet chunks."""
    root = policies_dir or SETTINGS.policies_dir
    if not root.exists():
        return []

    chunks: list[PolicyChunk] = []
    for path in sorted(root.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        header_match = re.search(r"\b([A-Z]{2,5}-[A-Z0-9-]+)\b", raw)
        policy_id = header_match.group(1) if header_match else path.stem.upper()

        blocks = [b.strip() for b in re.split(r"\n\s*\n", raw) if b.strip()]
        for block in blocks:
            lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            if len(lines) > 1 and lines[0].startswith("#"):
                prefix = lines[0].lstrip("#").strip()
                for ln in lines[1:]:
                    chunks.append(
                        PolicyChunk(
                            policy_id=policy_id,
                            source_file=path.name,
                            text=f"{prefix} — {ln.lstrip('-* ').strip()}",
                        )
                    )
            else:
                chunks.append(
                    PolicyChunk(
                        policy_id=policy_id,
                        source_file=path.name,
                        text=" ".join(lines),
                    )
                )
    return chunks


def retrieve_policies(query: str, top_k: int = 3) -> list[PolicyChunk]:
    """Score policy chunks by query token overlap (Jaccard-style against query)."""
    chunks = load_policy_chunks()
    query_tokens = _tokenize(query)
    if not query_tokens or not chunks:
        return []

    scored: list[PolicyChunk] = []
    for chunk in chunks:
        doc_tokens = _tokenize(chunk.text)
        overlap = len(query_tokens & doc_tokens) / len(query_tokens)
        scored.append(
            PolicyChunk(
                policy_id=chunk.policy_id,
                source_file=chunk.source_file,
                text=chunk.text,
                score=round(overlap, 4),
            )
        )

    scored.sort(key=lambda c: c.score, reverse=True)
    return scored[:top_k]
