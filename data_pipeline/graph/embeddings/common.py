import pickle
from pathlib import Path
import networkx as nx

import json
import torch
from torch_geometric.data import Dataset, Data
from torch_geometric.utils import from_networkx


def load_graphs(graph_root):

    graphs = []
    metadata = []

    graph_root = Path(graph_root)
    family_dirs = [d for d in graph_root.iterdir() if d.is_dir()]

    for family_dir in sorted(family_dirs):
        family = family_dir.name
        for graph_file in sorted(family_dir.glob("*.gpickle")):
            with open(graph_file, "rb") as f:
                G = pickle.load(f)

            graphs.append(G)
            metadata.append({
                "sample_id": graph_file.stem,
                "family": family,
                "graph_path": str(graph_file),
            })

    return graphs, metadata


def prepare_graph_for_karateclub(G):

    mapping = {node: idx for idx, node in enumerate(G.nodes())}
    G2 = nx.relabel_nodes(G, mapping, copy=True)

    for original_node, new_node in mapping.items():
        if "feature" not in G2.nodes[new_node]:
            G2.nodes[new_node]["feature"] = str(original_node)

    return G2