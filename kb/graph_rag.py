"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    g = g or graph()
    q_canon = canon(question)
    matches = []
    for n, d in g.nodes(data=True):
        if d.get("type") in ("Page", "Section"):
            continue
        lbl = canon(d.get("label", ""))
        if not lbl:
            continue
        if " " not in lbl and "." not in lbl and len(lbl) < 4:
            continue
        if re.search(rf"(?<![a-z0-9.]){re.escape(lbl)}(?![a-z0-9.])", q_canon):
            matches.append((len(lbl), n))
    matches.sort(key=lambda x: (-x[0], x[1]))
    out = [n for _, n in matches]
    added_pages = 0
    for c in get_retriever().search(question, k_pages * 4):
        pn = f"page:{c['slug']}"
        if pn in g and pn not in out:
            out.append(pn)
            added_pages += 1
            if added_pages >= k_pages:
                break
    return list(dict.fromkeys(out))


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    start_set = {s for s in start if s in g}
    visited = set(start_set)
    queue = deque((s, 0) for s in start if s in g)
    seen_edges = set()
    traversed: list[tuple] = []
    while queue:
        cur, dist = queue.popleft()
        if dist >= hops:
            continue
        if cur not in start_set and g.degree(cur) > HUB_DEGREE:
            continue
        for u, v, k, d in list(g.out_edges(cur, keys=True, data=True)) + list(g.in_edges(cur, keys=True, data=True)):
            if d.get("relation") in SKIP_RELATIONS:
                continue
            if (u, v, k) not in seen_edges:
                seen_edges.add((u, v, k))
                traversed.append((u, v, d))
            nxt = v if u == cur else u
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, dist + 1))
    return visited, traversed


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used).

    * Facts: keep llm-layer and RELATED/LINKS_TO/MENTIONS edges, rank them with _edge_score,
      keep the top MAX_FACTS, one line each:
          Chart.layout -[REQUIRES]-> chart.load   [graph-nexus-api-chart-layout] "evidence..."
      (llm edges carry an evidence quote; other edges just the source slug).
    * Passages: for the reached pages (page:<slug> nodes), rank them by how many kept facts
      cite them, keep MAX_PAGES, and add the best BM25 chunk *from that page* for the question.
      Format passages as "[slug] text" so generate() can cite them.
    """
    q_toks = set(tokenize(question))
    keep_rels = {"RELATED", "LINKS_TO", "MENTIONS"}
    candidates = [
        (u, v, d) for u, v, d in edges
        if d.get("layer") == "llm" or d.get("relation") in keep_rels
    ]
    candidates.sort(key=lambda e: -_edge_score(e[2], q_toks, g, e[0], e[1]))
    kept = candidates[:MAX_FACTS]

    fact_lines = []
    page_counts: dict[str, int] = {}
    for u, v, d in kept:
        src = d.get("source", "")
        line = f"{_label(g, u)} -[{d.get('relation')}]-> {_label(g, v)}   [{src}]"
        if d.get("layer") == "llm" and d.get("evidence"):
            line += f' "{d["evidence"]}"'
        fact_lines.append(line)
        for node in (u, v):
            if node.startswith("page:"):
                s = node.split(":", 1)[1]
                page_counts[s] = page_counts.get(s, 0) + 1
        if src and src not in ("api", "derived", "similar") and f"page:{src}" in nodes:
            page_counts[src] = page_counts.get(src, 0) + 1

    reached_slugs = [n.split(":", 1)[1] for n in nodes if n.startswith("page:")]
    reached_slugs.sort(key=lambda s: (-page_counts.get(s, 0), s))
    top_slugs = reached_slugs[:MAX_PAGES]

    ret = get_retriever()
    q_scores = ret.bm25.scores(tokenize(question))
    by_slug: dict[str, tuple[float, dict]] = {}
    for idx, ch in enumerate(ret.chunks):
        sl = ch["slug"]
        if sl in top_slugs:
            sc = q_scores[idx]
            if sl not in by_slug or sc > by_slug[sl][0]:
                by_slug[sl] = (sc, ch)

    passage_blocks = []
    used_slugs = []
    for sl in top_slugs:
        if sl in by_slug:
            passage_blocks.append(f"[{sl}] {by_slug[sl][1]['text']}")
            used_slugs.append(sl)

    parts = []
    if fact_lines:
        parts.append("Graph facts:\n" + "\n".join(fact_lines))
    if passage_blocks:
        parts.append("Supporting passages:\n" + "\n\n".join(passage_blocks))
    return "\n\n".join(parts), used_slugs


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
