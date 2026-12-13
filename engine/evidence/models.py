"""
Plain data model for the evidence graph. JSON-serialisable, no dependencies.

Relations are deliberately neutral. An edge says two things refer to the same
named thing (a feature, a file); it never claims one caused the other.
"""

from dataclasses import asdict, dataclass, field

NODE_KINDS = ('issue', 'feature', 'code_finding', 'file', 'root_cause')
RELATIONS = {
    'flags': 'the dataset check reports a problem with this feature',
    'mentions': 'the flagged code line names this feature as a string literal',
    'located_in': 'the code finding is in this file',
    'refers_to': 'the root-cause summary names this feature',
    'based_on': 'the root-cause summary lists this check as its source',
}
SEVERITY_RANK = {'NONE': 0, 'LOW': 1, 'MEDIUM': 2, 'HIGH': 3, 'CRITICAL': 4}


@dataclass
class Node:
    id: str
    kind: str
    label: str
    severity: str = 'NONE'
    source: str = ''
    facts: dict = field(default_factory=dict)     # numbers and short strings a report may quote

    def __post_init__(self):
        if self.kind not in NODE_KINDS:
            raise ValueError(f'unknown node kind {self.kind}')
        self.facts = {k: v for k, v in (self.facts or {}).items() if v is not None}
        self.severity = (self.severity or 'NONE').upper()
        if self.severity not in SEVERITY_RANK:
            self.severity = 'NONE'


@dataclass
class Edge:
    source: str
    target: str
    relation: str
    evidence: str = ''

    def __post_init__(self):
        if self.relation not in RELATIONS:
            raise ValueError(f'unknown relation {self.relation}')


class EvidenceGraph:
    def __init__(self):
        self.nodes = {}
        self.edges = []
        self._edge_keys = set()

    def add_node(self, node):
        existing = self.nodes.get(node.id)
        if existing is None:
            self.nodes[node.id] = node
            return node
        if SEVERITY_RANK[node.severity] > SEVERITY_RANK[existing.severity]:
            existing.severity = node.severity
        existing.facts.update({k: v for k, v in node.facts.items() if k not in existing.facts})
        return existing

    def add_edge(self, edge):
        if edge.source not in self.nodes or edge.target not in self.nodes:
            raise KeyError('both ends of an edge must be nodes')
        key = (edge.source, edge.target, edge.relation)
        if key not in self._edge_keys:
            self._edge_keys.add(key)
            self.edges.append(edge)

    def neighbours(self, node_id):
        return [e.target if e.source == node_id else e.source for e in self.edges
                if node_id in (e.source, e.target)]

    def to_dict(self):
        return {'nodes': [asdict(n) for n in self.nodes.values()], 'edges': [asdict(e) for e in self.edges]}

    @classmethod
    def from_dict(cls, data):
        graph = cls()
        for node in data.get('nodes', []):
            graph.add_node(Node(**node))
        for edge in data.get('edges', []):
            graph.add_edge(Edge(**edge))
        return graph
