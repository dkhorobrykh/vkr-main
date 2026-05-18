from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .models import Chain, Edge, EventGraph, expand_event_ids
from .weights import START_EVENT_TYPES, WeightConfig, event_significance


@dataclass(frozen=True)
class SearchConfig:
    start_event_types: Set[str] = field(default_factory=lambda: set(START_EVENT_TYPES))
    min_path_length: int = 2
    max_path_length: int = 6
    max_path_duration: timedelta = timedelta(minutes=120)
    min_edge_weight: float = 0.35
    min_path_score: float = 0.45
    top_n: int = 50
    max_next_per_node: Optional[int] = 12
    only_maximal_paths: bool = False
    dedup_jaccard_threshold: float = 0.0
    weight_config: WeightConfig = field(default_factory=WeightConfig)


class TimeWeightedPathSearch:

    def __init__(self, config: SearchConfig | None = None):
        self.config = config or SearchConfig()

    def reconstruct(self, graph: EventGraph) -> List[Chain]:
        chains_by_path: Dict[Tuple[str, ...], Chain] = {}
        ordered_events = graph.sorted_events()
        start_types = {event_type.upper() for event_type in self.config.start_event_types}
        sorted_adjacency = self._prepare_adjacency(graph)

        for event in ordered_events:
            if event.type_upper in start_types:
                self._dfs(graph, sorted_adjacency, (event.event_id,), tuple(), tuple(), tuple(), chains_by_path)

        chains = sorted(chains_by_path.values(), key=lambda chain: (-chain.score, chain.event_ids))
        chains = deduplicate_similar_chains(
            chains,
            graph,
            jaccard_threshold=self.config.dedup_jaccard_threshold,
            limit=self.config.top_n,
        )
        return chains[: self.config.top_n]

    def _prepare_adjacency(self, graph: EventGraph) -> Dict[str, List[Edge]]:

        limit = self.config.max_next_per_node
        prepared: Dict[str, List[Edge]] = {}
        for source, edges in graph.adjacency.items():
            filtered = [edge for edge in edges if edge.weight >= self.config.min_edge_weight]
            ordered = sorted(
                filtered,
                key=lambda e: (-e.weight, graph.events[e.target].timestamp, e.target),
            )
            if limit and limit > 0:
                ordered = ordered[:limit]
            prepared[source] = ordered
        return prepared

    def _dfs(
        self,
        graph: EventGraph,
        sorted_adjacency: Dict[str, List[Edge]],
        path: Tuple[str, ...],
        edge_weights: Tuple[float, ...],
        edge_relations: Tuple[Tuple[str, ...], ...],
        bridge_info: Tuple[Tuple[str, ...], ...],
        chains_by_path: Dict[Tuple[str, ...], Chain],
    ) -> None:
        current_id = path[-1]
        current = graph.events[current_id]
        first = graph.events[path[0]]
        candidate_edges: List[Edge] = []

        if len(path) < self.config.max_path_length:
            for edge in sorted_adjacency.get(current_id, []):
                if edge.target in path:
                    continue
                nxt = graph.events[edge.target]
                if nxt.timestamp <= current.timestamp:
                    continue
                if nxt.timestamp - first.timestamp > self.config.max_path_duration:
                    continue
                candidate_edges.append(edge)

        is_terminal = not candidate_edges
        if len(path) >= self.config.min_path_length and (
            not self.config.only_maximal_paths or is_terminal
        ):
            score = self.score_path(graph, path, edge_weights)
            if score >= self.config.min_path_score:
                chains_by_path[path] = Chain(path, score, edge_weights, edge_relations, bridge_info)

        for edge in candidate_edges:
            self._dfs(
                graph,
                sorted_adjacency,
                path + (edge.target,),
                edge_weights + (edge.weight,),
                edge_relations + (edge.relations,),
                bridge_info + (edge.bridge_info,),
                chains_by_path,
            )

    def score_path(self, graph: EventGraph, path: Sequence[str], edge_weights: Sequence[float]) -> float:
        k = len(path)
        if k == 0:
            return 0.0
        if k == 1:
            return event_significance(graph.events[path[0]])

        avg_edge_weight = sum(edge_weights) / (k - 1)
        avg_event_significance = sum(event_significance(graph.events[event_id]) for event_id in path) / k
        mu = self.config.weight_config.mu
        return mu * avg_edge_weight + (1.0 - mu) * avg_event_significance


def _validate_similarity_threshold(value: float, name: str) -> float:
    if value < 0.0 or value > 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {value}")
    return value


def _chain_event_set(chain: Chain, graph: EventGraph) -> Set[str]:

    expanded = expand_event_ids(chain.event_ids, graph.events)
    return set(expanded or chain.event_ids)


def jaccard_similarity(left: Set[str], right: Set[str]) -> float:

    if not left and not right:
        return 1.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def deduplicate_similar_chains(
    chains: Sequence[Chain],
    graph: EventGraph,
    *,
    jaccard_threshold: float = 0.0,
    limit: int | None = None,
) -> List[Chain]:

    jaccard_threshold = _validate_similarity_threshold(jaccard_threshold, "jaccard_threshold")
    if jaccard_threshold <= 0.0:
        return list(chains)

    selected: List[Chain] = []
    selected_sets: List[Set[str]] = []

    for chain in chains:
        if limit is not None and len(selected) >= limit:
            break
        current_set = _chain_event_set(chain, graph)
        duplicate = any(
            jaccard_similarity(current_set, selected_set) >= jaccard_threshold
            for selected_set in selected_sets
        )
        if not duplicate:
            selected.append(chain)
            selected_sets.append(current_set)

    return selected
