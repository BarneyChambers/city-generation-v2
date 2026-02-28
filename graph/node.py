from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from graph.edge import Edge


class Node:
    __slots__ = ("id", "position", "split_number", "edges")

    def __init__(self, node_id: int, position: np.ndarray,
                 split_number: float = 0.0) -> None:
        self.id: int = node_id
        self.position: np.ndarray = np.asarray(position, dtype=np.float64)
        self.split_number: float = split_number
        self.edges: list[Edge] = []

    @property
    def degree(self) -> int:
        return len(self.edges)

    def neighbors(self) -> list[Node]:
        result: list[Node] = []
        for e in self.edges:
            other = e.node_b if e.node_a is self else e.node_a
            result.append(other)
        return result

    def is_connected_to(self, other: Node) -> bool:
        for e in self.edges:
            if e.node_a is other or e.node_b is other:
                return True
        return False

    def __repr__(self) -> str:
        return f"Node({self.id}, pos={self.position}, deg={self.degree})"
