from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class TopologicalNode:
    name: str
    x: float
    y: float
    neighbors: tuple[str, ...]


@dataclass(frozen=True)
class TopologicalMap:
    node_names: np.ndarray
    node_coords: np.ndarray
    connected_nodes: tuple[np.ndarray, ...]
    node_diffs2d: np.ndarray
    node_distances: np.ndarray
    name_to_index: dict[str, int]

    @classmethod
    def from_nodes(cls, nodes: Sequence[TopologicalNode]) -> "TopologicalMap":
        if not nodes:
            raise ValueError("TopologicalMap requires at least one node.")

        node_names = np.array([node.name for node in nodes], dtype=object)
        node_coords = np.array([[node.x, node.y] for node in nodes], dtype=np.float64)
        name_to_index = {name: index for index, name in enumerate(node_names.tolist())}

        connected_nodes: list[np.ndarray] = []
        for node in nodes:
            neighbor_indices = []
            for neighbor_name in node.neighbors:
                if neighbor_name not in name_to_index:
                    raise ValueError(
                        f"Node {node.name!r} references unknown neighbor {neighbor_name!r}."
                    )
                neighbor_indices.append(name_to_index[neighbor_name])
            connected_nodes.append(np.array(neighbor_indices, dtype=np.int64))

        node_diffs2d = node_coords[None, :, :] - node_coords[:, None, :]
        node_distances = np.linalg.norm(node_diffs2d, axis=2)

        return cls(
            node_names=node_names,
            node_coords=node_coords,
            connected_nodes=tuple(connected_nodes),
            node_diffs2d=node_diffs2d,
            node_distances=node_distances,
            name_to_index=name_to_index,
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "TopologicalMap":
        raw_nodes = payload.get("nodes")
        if isinstance(raw_nodes, (str, bytes)) or not isinstance(raw_nodes, Sequence):
            raise ValueError("TopologicalMap payload must contain a 'nodes' sequence.")

        nodes: list[TopologicalNode] = []
        for raw_node in raw_nodes:
            if not isinstance(raw_node, Mapping):
                raise ValueError("Each node entry must be a mapping.")

            neighbors = raw_node.get("neighbors", ())
            if isinstance(neighbors, (str, bytes)) or not isinstance(neighbors, Sequence):
                raise ValueError("Node 'neighbors' must be a sequence of node names.")

            nodes.append(
                TopologicalNode(
                    name=str(raw_node["name"]),
                    x=float(raw_node["x"]),
                    y=float(raw_node["y"]),
                    neighbors=tuple(str(neighbor) for neighbor in neighbors),
                )
            )

        return cls.from_nodes(nodes)

    @classmethod
    def from_json(cls, path: str | Path) -> "TopologicalMap":
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls.from_dict(payload)

    @property
    def num_nodes(self) -> int:
        return int(self.node_coords.shape[0])

    def node_index(self, node_name: str | int) -> int:
        if isinstance(node_name, (int, np.integer)):
            index = int(node_name)
            if index < 0 or index >= self.num_nodes:
                raise IndexError(f"Node index {index} is out of range.")
            return index

        try:
            return self.name_to_index[str(node_name)]
        except KeyError as exc:
            raise KeyError(f"Unknown node name {node_name!r}.") from exc

    def node_name(self, node_index: int) -> str:
        return str(self.node_names[self.node_index(node_index)])
