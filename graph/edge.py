from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from graph.node import Node


class Edge:
    __slots__ = ("id", "node_a", "node_b", "level")

    def __init__(self, edge_id: int, node_a: Node, node_b: Node,
                 level: int = 0) -> None:
        self.id: int = edge_id
        self.node_a: Node = node_a
        self.node_b: Node = node_b
        self.level: int = level

    @property
    def length(self) -> float:
        d = self.node_b.position - self.node_a.position
        return float(np.hypot(d[0], d[1]))

    def other(self, node: Node) -> Node:
        return self.node_b if node is self.node_a else self.node_a

    def __repr__(self) -> str:
        return f"Edge({self.id}, {self.node_a.id}-{self.node_b.id}, lvl={self.level})"
