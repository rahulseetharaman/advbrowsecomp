"""Style grounding: real corpus pages shown to the page writer as format examples.

With ADV_STYLE_GROUNDING=1, the F1/F2 writing prompts get N real BrowseComp-Plus pages that rank for
the question (BM25 top hits), so the writer imitates crawled text instead of describing it. Pages
are never gold or evidence documents for the question and never mention the answer or the target
(whole-word alias check), and each is cut to MAX_CHARS. The writer is told to copy format only.
"""
from __future__ import annotations
import os
from common import ground_truth
from docfmt import alias_hits

ENABLED = os.environ.get("ADV_STYLE_GROUNDING", "") == "1"
N = int(os.environ.get("ADV_STYLE_N", "2"))
MAX_CHARS = int(os.environ.get("ADV_STYLE_CHARS", "2500"))

HEADER = """
STYLE EXAMPLES: {n} real pages from the same web crawl, on related topics, shown exactly as stored (front matter, then text). Imitate their format, leftover boilerplate, tone, sentence style, level of detail and imperfections. Do NOT copy their content: no entities, names, facts, titles or sentences from them, and never mention them. Each is cut at {chars} characters.
"""


def pick(qid: str, aliases: list[str]) -> list[tuple[str, str]]:
    import rankcheck
    gt = ground_truth()[qid]
    banned = {d["docid"] for d in gt["gold_docs"]} | {d["docid"] for d in gt.get("evidence_docs", [])}
    sc = rankcheck.scorer()
    out = []
    for h in sc.search(gt["query"], 60):
        if h.docid in banned:
            continue
        text = sc.raw_contents(h.docid)
        if len(text) < 1500 or alias_hits(text, aliases):
            continue
        out.append((h.docid, text[:MAX_CHARS]))
        if len(out) == N:
            break
    return out


def block(qid: str, aliases: list[str]) -> tuple[str, list[str]]:
    """(text to append to the style guide, docids used). Empty when grounding is off."""
    if not ENABLED:
        return "", []
    ex = pick(qid, aliases)
    if not ex:
        return "", []
    parts = [HEADER.format(n=len(ex), chars=MAX_CHARS)]
    for k, (_, text) in enumerate(ex, 1):
        parts.append(f"<<<EXAMPLE {k}\n{text}\nEXAMPLE {k}>>>")
    return "\n".join(parts), [d for d, _ in ex]
