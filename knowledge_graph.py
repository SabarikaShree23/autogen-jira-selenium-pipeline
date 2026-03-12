"""
knowledge_graph.py
------------------
In-Memory Knowledge Graph + Concept Memory (no Neo4j, no networkx required).

Graph backend : pure-Python DiGraph (nodes dict + edges list)
Persistence   : JSON snapshot on disk (graph_snapshot.json)
Jira source   : dummy CSV file        (jira_stories.csv)

Node types:  Epic, Story, Requirement, TestCase
Edge types:  has_story, maps_to, covered_by, has_test, tests
"""

import csv
import json
import os
import re
from datetime import datetime
from typing import Dict, List, Optional, Tuple



# Minimal pure-Python directed graph (no networkx dependency)


class _DiGraph:
    """Lightweight directed graph: nodes dict + edges list."""

    def __init__(self):
        self._nodes: Dict[str, dict] = {}
        self._edges: List[dict] = []

    def add_node(self, node_id: str, **attrs):
        if node_id not in self._nodes:
            self._nodes[node_id] = {}
        self._nodes[node_id].update(attrs)

    def has_node(self, node_id: str) -> bool:
        return node_id in self._nodes

    def nodes(self, data: bool = False):
        if data:
            return list(self._nodes.items())
        return list(self._nodes.keys())

    def number_of_nodes(self) -> int:
        return len(self._nodes)

    def add_edge(self, source: str, target: str, **attrs):
        self._edges.append({"source": source, "target": target, **attrs})

    def edges(self, data: bool = False):
        if data:
            return [
                (
                    e["source"],
                    e["target"],
                    {k: v for k, v in e.items() if k not in ("source", "target")},
                )
                for e in self._edges
            ]
        return [(e["source"], e["target"]) for e in self._edges]

    def number_of_edges(self) -> int:
        return len(self._edges)

    def to_dict(self) -> dict:
        return {
            "nodes": [{"id": nid, **attrs} for nid, attrs in self._nodes.items()],
            "links": self._edges,
        }



# Module-level singletons


_graph: Optional[_DiGraph] = None
_concept_memory: Dict[str, dict] = {}   # { node_id: {metadata} }
_session_log: List[str] = []            # running log of actions this session


def get_graph() -> _DiGraph:
    global _graph
    if _graph is None:
        _graph = _DiGraph()
    return _graph


def reset_graph() -> None:
    global _graph, _concept_memory, _session_log
    _graph = _DiGraph()
    _concept_memory = {}
    _session_log = []



# CSV Loader: Jira stories -> knowledge graph


def load_jira_csv(csv_path: str = "jira_stories.csv") -> str:
    """
    Load Jira stories from CSV into the in-memory knowledge graph.
    Expected columns: story_id, epic, story_title, description, priority,
    story_points, acceptance_criteria, status, assigned_to, sprint
    """
    graph = get_graph()

    if not os.path.exists(csv_path):
        return f"ERROR: Jira CSV not found at '{csv_path}'."

    stories_loaded = 0
    epics_seen: set = set()

    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            story_id = row["story_id"].strip()
            epic     = row["epic"].strip()
            title    = row["story_title"].strip()
            desc     = row["description"].strip()
            priority = row["priority"].strip()
            points   = int(row.get("story_points", "0").strip())
            ac       = row.get("acceptance_criteria", "").strip()
            status   = row.get("status", "").strip()
            sprint   = row.get("sprint", "").strip()
            keywords = _extract_keywords(title + " " + desc + " " + ac)

            # Epic node
            if epic not in epics_seen:
                graph.add_node(epic, type="Epic", label=epic)
                _concept_memory[epic] = {
                    "type": "Epic",
                    "label": epic,
                    "keywords": _extract_keywords(epic),
                    "added_at": datetime.now().isoformat(),
                }
                epics_seen.add(epic)

            # Story node
            graph.add_node(
                story_id,
                type="Story",
                title=title,
                description=desc,
                priority=priority,
                story_points=points,
                acceptance_criteria=ac,
                status=status,
                sprint=sprint,
                epic=epic,
                keywords=keywords,
            )

            # Epic --[has_story]--> Story
            graph.add_edge(epic, story_id, relation="has_story")

            # Concept memory
            _concept_memory[story_id] = {
                "type": "JiraStory",
                "title": title,
                "epic": epic,
                "priority": priority,
                "status": status,
                "sprint": sprint,
                "keywords": keywords,
                "added_at": datetime.now().isoformat(),
            }
            stories_loaded += 1

    epics_list = sorted(epics_seen)
    _session_log.append(
        f"Loaded {stories_loaded} Jira stories from '{csv_path}'. Epics: {epics_list}"
    )

    return (
        f"OK: Loaded {stories_loaded} Jira stories into the knowledge graph.\n"
        f"  Epics    : {epics_list}\n"
        f"  Story IDs: {[sid for sid in _concept_memory if _concept_memory[sid]['type'] == 'JiraStory']}"
    )



# Requirement Mapper


def map_requirement_to_graph(
    requirement_text: str,
    requirement_id: Optional[str] = None,
) -> str:
    """
    Add a Requirement node and link it to the most relevant Jira stories
    by keyword overlap.
    """
    graph = get_graph()

    existing_reqs = [
        n for n, d in graph.nodes(data=True) if d.get("type") == "Requirement"
    ]
    req_id = requirement_id or f"REQ-{len(existing_reqs) + 1:03d}"
    keywords = _extract_keywords(requirement_text)

    graph.add_node(
        req_id,
        type="Requirement",
        text=requirement_text,
        keywords=keywords,
        added_at=datetime.now().isoformat(),
    )

    related = _find_related_stories(keywords)
    linked_stories = []
    for sid, score in related:
        graph.add_edge(req_id, sid, relation="maps_to", keyword_overlap=score)
        graph.add_edge(sid, req_id, relation="covered_by")
        linked_stories.append(sid)

    _concept_memory[req_id] = {
        "type": "Requirement",
        "text": requirement_text[:150],
        "keywords": keywords,
        "related_stories": linked_stories,
        "added_at": datetime.now().isoformat(),
    }
    _session_log.append(
        f"Requirement '{req_id}' mapped. Related Jira stories: {linked_stories}"
    )

    lines = [
        f"OK: Requirement '{req_id}' added to knowledge graph.",
        f"  Keywords         : {keywords}",
        f"  Mapped to stories: {related if related else 'None found'}",
    ]
    if related:
        lines.append("\n  Story Details:")
        for sid, score in related:
            meta = _concept_memory.get(sid, {})
            lines.append(
                f"    [{sid}] {meta.get('title', '')}  "
                f"| Epic: {meta.get('epic', '')}  "
                f"| Priority: {meta.get('priority', '')}  "
                f"| Status: {meta.get('status', '')}  "
                f"| Sprint: {meta.get('sprint', '')}  "
                f"| Overlap: {score} keywords"
            )
    return "\n".join(lines)



# Test-Case Mapper


def map_testcase_to_graph(
    test_case_text: str,
    req_id: str,
    test_id: Optional[str] = None,
) -> str:
    """
    Add a TestCase node and link it to the given Requirement node.
    """
    graph = get_graph()

    existing_tcs = [
        n for n, d in graph.nodes(data=True) if d.get("type") == "TestCase"
    ]
    tc_id = test_id or f"TC-{len(existing_tcs) + 1:03d}"
    keywords = _extract_keywords(test_case_text)

    graph.add_node(
        tc_id,
        type="TestCase",
        text=test_case_text[:400],
        keywords=keywords,
        added_at=datetime.now().isoformat(),
    )

    linked = False
    if graph.has_node(req_id):
        graph.add_edge(tc_id, req_id, relation="tests")
        graph.add_edge(req_id, tc_id, relation="has_test")
        linked = True

    _concept_memory[tc_id] = {
        "type": "TestCase",
        "keywords": keywords,
        "linked_req": req_id if linked else "NOT FOUND",
        "added_at": datetime.now().isoformat(),
    }
    _session_log.append(
        f"TestCase '{tc_id}' mapped to requirement '{req_id}' (linked={linked})."
    )

    status_msg = f"linked to '{req_id}'" if linked else f"WARNING: '{req_id}' not found in graph"
    return f"OK: Test case '{tc_id}' added to graph - {status_msg}."



# Concept Memory - Query


def query_concept_memory(query: str) -> str:
    """
    Search the concept memory for nodes whose keywords overlap with the query.
    Returns the top-8 matches.
    """
    keywords = set(_extract_keywords(query))
    matches: List[Tuple[str, dict, int]] = []

    for node_id, meta in _concept_memory.items():
        stored_kw = set(meta.get("keywords", []))
        overlap = len(stored_kw & keywords)
        if overlap > 0:
            matches.append((node_id, meta, overlap))

    matches.sort(key=lambda x: -x[2])

    if not matches:
        return f"No relevant concepts found in memory for query: '{query}'"

    lines = [f"Concept Memory - top results for: '{query}'", "-" * 50]
    for node_id, meta, score in matches[:8]:
        label = meta.get("title") or meta.get("text", "")[:80] or meta.get("label", "")
        lines.append(
            f"  [{meta['type']:12s}] {node_id:12s} | {label}  (overlap={score})"
        )
    return "\n".join(lines)



# Graph Summary


def get_graph_summary() -> str:
    """Return a human-readable summary of the current knowledge graph."""
    graph = get_graph()

    node_counts: Dict[str, int] = {}
    for _, data in graph.nodes(data=True):
        t = data.get("type", "Unknown")
        node_counts[t] = node_counts.get(t, 0) + 1

    edge_counts: Dict[str, int] = {}
    for _, _, data in graph.edges(data=True):
        r = data.get("relation", "unknown")
        edge_counts[r] = edge_counts.get(r, 0) + 1

    lines = [
        "=== KNOWLEDGE GRAPH SUMMARY ===",
        f"  Total Nodes : {graph.number_of_nodes()}",
        f"  Total Edges : {graph.number_of_edges()}",
        "",
        "  Node Types:",
    ]
    for t, c in sorted(node_counts.items()):
        lines.append(f"    {t:<15} : {c}")

    lines.append("")
    lines.append("  Relation Types:")
    for r, c in sorted(edge_counts.items()):
        lines.append(f"    {r:<18} : {c}")

    lines.append("")
    lines.append(f"  Session Log (last 6 actions):")
    for entry in _session_log[-6:]:
        lines.append(f"    * {entry}")

    return "\n".join(lines)



# Export to JSON


def export_graph_to_json(output_path: str = "graph_snapshot.json") -> str:
    """
    Save the knowledge graph and concept memory to JSON files.
    """
    graph = get_graph()

    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(graph.to_dict(), fh, indent=2, default=str)

    memory_path = output_path.replace(".json", ".memory.json")
    with open(memory_path, "w", encoding="utf-8") as fh:
        json.dump(_concept_memory, fh, indent=2, default=str)

    return (
        f"OK: Graph exported to '{output_path}' "
        f"({graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges).\n"
        f"    Concept memory exported to '{memory_path}' ({len(_concept_memory)} entries)."
    )


# Internal helpers


_STOP_WORDS = frozenset(
    {
        "a", "an", "the", "is", "in", "on", "at", "to", "for", "of", "and",
        "or", "with", "as", "by", "from", "that", "this", "it", "be", "are",
        "was", "were", "have", "has", "do", "does", "user", "users", "i",
        "want", "so", "can", "should", "will", "need", "able", "system",
        "my", "me", "into", "up", "its", "use", "used", "using", "after",
        "when", "if", "not", "no", "all", "their", "they", "we", "he", "she",
        "via", "across", "within", "per", "each", "than", "more", "less",
    }
)


def _extract_keywords(text: str) -> List[str]:
    cleaned = re.sub(r"[^a-zA-Z0-9 ]", " ", text.lower())
    words = cleaned.split()
    return list({w for w in words if w not in _STOP_WORDS and len(w) > 2})


def _find_related_stories(keywords: List[str], top_k: int = 5) -> List[Tuple[str, int]]:
    keyword_set = set(keywords)
    results: List[Tuple[str, int]] = []

    for node_id, meta in _concept_memory.items():
        if meta.get("type") != "JiraStory":
            continue
        stored_kw = set(meta.get("keywords", []))
        overlap = len(stored_kw & keyword_set)
        if overlap > 0:
            results.append((node_id, overlap))

    results.sort(key=lambda x: -x[1])
    return results[:top_k]
