"""
provenance_graph.py — Layer 4: Claim-Source-Author Provenance Graph.
Maintains relational nodes (Claims, Sources, Authors) and weighted edges to track provenance.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


@dataclass
class ProvenanceNode:
    id: str
    node_type: str  # "claim", "source", "author", "query"
    label: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProvenanceEdge:
    source_id: str
    target_id: str
    relation: str  # "PRODUCED_BY", "SUPPORTS", "CONTRADICTS", "CITES"
    weight: float = 1.0


class ProvenanceGraph:
    """Graph structure capturing the complete derivation lineage of claims and sources."""

    def __init__(self):
        self.nodes: Dict[str, ProvenanceNode] = {}
        self.edges: List[ProvenanceEdge] = []

    def add_node(self, node_id: str, node_type: str, label: str, metadata: Optional[Dict[str, Any]] = None) -> ProvenanceNode:
        if node_id not in self.nodes:
            node = ProvenanceNode(id=node_id, node_type=node_type, label=label, metadata=metadata or {})
            self.nodes[node_id] = node
            return node
        if metadata:
            self.nodes[node_id].metadata.update(metadata)
        return self.nodes[node_id]

    def add_edge(self, source_id: str, target_id: str, relation: str, weight: float = 1.0):
        # Prevent exact duplicate edges
        for edge in self.edges:
            if edge.source_id == source_id and edge.target_id == target_id and edge.relation == relation:
                edge.weight = weight
                return
        self.edges.append(ProvenanceEdge(source_id=source_id, target_id=target_id, relation=relation, weight=weight))

    def get_provenance_for_claim(self, claim_id: str) -> Dict[str, Any]:
        """Retrieve all sources and authors supporting or contradicting a given claim."""
        sources = []
        authors = []
        contradictions = []

        for edge in self.edges:
            if edge.target_id == claim_id and edge.relation == "SUPPORTS":
                source_node = self.nodes.get(edge.source_id)
                if source_node:
                    sources.append(source_node)
                    # Find author of this source
                    for a_edge in self.edges:
                        if a_edge.target_id == source_node.id and a_edge.relation == "PRODUCED_BY":
                            author_node = self.nodes.get(a_edge.source_id)
                            if author_node and author_node not in authors:
                                authors.append(author_node)

            elif edge.target_id == claim_id and edge.relation == "CONTRADICTS":
                c_node = self.nodes.get(edge.source_id)
                if c_node:
                    contradictions.append(c_node)

        return {
            "claim": self.nodes.get(claim_id),
            "supporting_sources": sources,
            "authors": authors,
            "contradicting_sources": contradictions,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodes": [
                {
                    "id": n.id,
                    "type": n.node_type,
                    "label": n.label,
                    "metadata": n.metadata,
                }
                for n in self.nodes.values()
            ],
            "edges": [
                {
                    "source": e.source_id,
                    "target": e.target_id,
                    "relation": e.relation,
                    "weight": e.weight,
                }
                for e in self.edges
            ],
        }
