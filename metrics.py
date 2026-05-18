from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Set, Tuple

from .models import Chain, EventGraph, NormalizedEvent, expand_event_ids


@dataclass(frozen=True)
class EvaluationConfig:
    false_path_jaccard_threshold: float = 0.5


def ground_truth_chains(events: Sequence[NormalizedEvent]) -> Dict[str, List[str]]:
    grouped: Dict[str, List[NormalizedEvent]] = defaultdict(list)
    for event in events:
        if event.attack_id:
            grouped[event.attack_id].append(event)
    truth = {}
    for attack_id, chain_events in grouped.items():
        ordered = sorted(
            chain_events,
            key=lambda e: (
                e.chain_step if e.chain_step is not None else 10**9,
                e.timestamp,
                e.event_id,
            ),
        )
        truth[attack_id] = [event.event_id for event in ordered]
    return truth


def evaluate_chains(
    chains: Sequence[Chain],
    graph: EventGraph,
    truth: Dict[str, List[str]],
    config: EvaluationConfig | None = None,
) -> Dict[str, float | int]:
    config = config or EvaluationConfig()
    truth_sets = {attack_id: set(event_ids) for attack_id, event_ids in truth.items()}
    found_expanded = [set(expand_event_ids(chain.event_ids, graph.events)) for chain in chains]

    best_precisions: List[float] = []
    best_recalls: List[float] = []
    best_f1s: List[float] = []
    best_jaccards: List[float] = []
    false_paths = 0

    for found in found_expanded:
        precision, recall, f1, jaccard = _best_match(found, truth_sets)
        best_precisions.append(precision)
        best_recalls.append(recall)
        best_f1s.append(f1)
        best_jaccards.append(jaccard)
        if jaccard < config.false_path_jaccard_threshold:
            false_paths += 1

    coverage_by_truth = []
    for truth_ids in truth_sets.values():
        if not truth_ids:
            continue
        best_recall = max((len(found & truth_ids) / len(truth_ids) for found in found_expanded), default=0.0)
        coverage_by_truth.append(best_recall)

    path_precision = _mean(best_precisions)
    path_recall = _mean(best_recalls)
    path_f1 = _mean(best_f1s)
    truth_coverage = _mean(coverage_by_truth)

    return {
        "chains_found": len(chains),
        "truth_chains": len(truth),
        "precision_mean": path_precision,
        "recall_mean": path_recall,
        "f1_mean": path_f1,
        "path_precision_mean": path_precision,
        "path_recall_mean": path_recall,
        "path_f1_mean": path_f1,
        "path_overlap_mean": _mean(best_jaccards),
        "path_completeness_mean": path_recall,
        "truth_coverage_mean": truth_coverage,
        "dataset_recall_mean": truth_coverage,
        "false_path_rate": false_paths / len(chains) if chains else 0.0,
    }


def graph_metrics(graph: EventGraph, chains: Sequence[Chain] | None = None) -> Dict[str, float | int]:
    n = len(graph.events)
    edges = graph.edges()
    m = len(edges)
    density = m / (n * (n - 1)) if n > 1 else 0.0
    avg_degree = m / n if n else 0.0
    clustering = _average_undirected_clustering(graph)
    diameter = _weak_component_diameter(graph)
    entropy = _path_entropy(graph, chains or [])
    return {
        "nodes": n,
        "edges": m,
        "average_out_degree": avg_degree,
        "density_directed": density,
        "average_clustering_undirected": clustering,
        "diameter_largest_weak_component": diameter,
        "path_entropy": entropy,
    }


def _best_match(found: Set[str], truth_sets: Dict[str, Set[str]]) -> Tuple[float, float, float, float]:
    if not found or not truth_sets:
        return 0.0, 0.0, 0.0, 0.0
    best = (0.0, 0.0, 0.0, 0.0)
    for truth in truth_sets.values():
        intersection = len(found & truth)
        precision = intersection / len(found) if found else 0.0
        recall = intersection / len(truth) if truth else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        union = len(found | truth)
        jaccard = intersection / union if union else 0.0
        candidate = (precision, recall, f1, jaccard)
        if candidate[3] > best[3]:
            best = candidate
    return best


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _undirected_neighbors(graph: EventGraph) -> Dict[str, Set[str]]:
    neighbors: Dict[str, Set[str]] = {event_id: set() for event_id in graph.events}
    for edge in graph.edges():
        neighbors[edge.source].add(edge.target)
        neighbors[edge.target].add(edge.source)
    return neighbors


def _average_undirected_clustering(graph: EventGraph) -> float:
    neighbors = _undirected_neighbors(graph)
    coefficients = []
    for node, nbs in neighbors.items():
        degree = len(nbs)
        if degree < 2:
            coefficients.append(0.0)
            continue
        possible = degree * (degree - 1) / 2
        actual = 0
        nbs_list = list(nbs)
        for i, a in enumerate(nbs_list):
            for b in nbs_list[i + 1 :]:
                if b in neighbors[a]:
                    actual += 1
        coefficients.append(actual / possible)
    return _mean(coefficients)


def _weak_component_diameter(graph: EventGraph) -> int:
    neighbors = _undirected_neighbors(graph)
    if not neighbors:
        return 0
    seen: Set[str] = set()
    components: List[Set[str]] = []
    for node in neighbors:
        if node in seen:
            continue
        comp = set()
        queue = deque([node])
        seen.add(node)
        while queue:
            current = queue.popleft()
            comp.add(current)
            for nxt in neighbors[current]:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        components.append(comp)
    largest = max(components, key=len)
    diameter = 0
    for node in largest:
        distances = _bfs_distances(node, neighbors, largest)
        if distances:
            diameter = max(diameter, max(distances.values()))
    return diameter


def _bfs_distances(start: str, neighbors: Dict[str, Set[str]], allowed: Set[str]) -> Dict[str, int]:
    distances = {start: 0}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for nxt in neighbors[current]:
            if nxt in allowed and nxt not in distances:
                distances[nxt] = distances[current] + 1
                queue.append(nxt)
    return distances


def _path_entropy(graph: EventGraph, chains: Sequence[Chain]) -> float:
    if not chains:
        return 0.0
    signatures = ["->".join(graph.events[event_id].event_type for event_id in chain.event_ids) for chain in chains]
    counts = Counter(signatures)
    total = sum(counts.values())
    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * math.log2(p)
    return entropy
