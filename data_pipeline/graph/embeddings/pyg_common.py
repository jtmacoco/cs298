import json
import pickle
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from torch_geometric.data import Data, Dataset
import networkx as nx

import gc
from torch_geometric.utils import from_networkx

from nlp.builders.common import iter_canonical_samples


def load_opcode_vocab(vocab_path):
    with open(vocab_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_family_to_idx(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_split_map():
    return {str(s["idx"]): s["split"] for s in iter_canonical_samples()}


def _build_split_index_from_cache(pt_cache_root, split_map):
    pt_files = sorted(Path(pt_cache_root).glob("*.pt"))
    split_index = {}
    print(f"Building split index from {len(pt_files)} cached .pt files...")
    for i, pt_file in enumerate(pt_files):
        data = torch.load(pt_file, weights_only=False)
        split_index[str(i)] = split_map.get(data.sample_id, "unknown")
    split_index_path = Path(pt_cache_root) / "split_index.json"
    with open(split_index_path, "w") as f:
        json.dump(split_index, f)
    print(f"Saved split index to {split_index_path}")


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


def nx_to_pyg_data(G, family, sample_id, graph_path, opcode_to_idx, family_to_idx):

    nodes = list(G.nodes())
    node_to_local = {node: i for i, node in enumerate(nodes)}

    x_vals = []
    for node in nodes:
        feature = G.nodes[node].get("feature", str(node))
        if feature not in opcode_to_idx:
            raise KeyError(f"Opcode '{feature}' missing from global vocab.")
        x_vals.append([opcode_to_idx[feature]])

    x = torch.tensor(x_vals, dtype=torch.long)

    edge_index_list = []
    edge_weight_list = []

    for u, v, attr in G.edges(data=True):
        edge_index_list.append([node_to_local[u], node_to_local[v]])
        edge_weight_list.append(float(attr.get("weight", 1.0)))

    if edge_index_list:
        edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
        edge_weight = torch.tensor(edge_weight_list, dtype=torch.float)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_weight = torch.empty((0,), dtype=torch.float)

    y = torch.tensor([family_to_idx[family]], dtype=torch.long)

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_weight=edge_weight,
        y=y,
    )

    data.sample_id = sample_id
    data.family = family
    data.graph_path = graph_path

    return data
def build_pyg_dataset(graph_root, vocab_path, family_to_idx_path, pt_cache_root):
    pt_cache_root = Path(pt_cache_root)
    pt_cache_root.mkdir(parents=True, exist_ok=True)

    opcode_to_idx = load_opcode_vocab(vocab_path)
    family_to_idx = load_family_to_idx(family_to_idx_path)
    split_index_path = pt_cache_root / "split_index.json"

    existing_files = list(pt_cache_root.glob("*.pt"))
    if len(existing_files) > 0:
        print(f"Found {len(existing_files)} cached PyG graphs. Skipping conversion.")
        if not split_index_path.exists():
            _build_split_index_from_cache(pt_cache_root, load_split_map())
        return CachedPyGDataset(pt_cache_root), opcode_to_idx, family_to_idx

    print("Converting NetworkX graphs to PyG .pt files...")

    split_map = load_split_map()
    split_index = {}

    graph_root = Path(graph_root)
    family_dirs = [d for d in graph_root.iterdir() if d.is_dir()]

    idx = 0
    for family_dir in sorted(family_dirs):
        family = family_dir.name
        for graph_file in sorted(family_dir.glob("*.gpickle")):

            with open(graph_file, "rb") as f:
                G = pickle.load(f)

            pyg_data = nx_to_pyg_data(
                G=G,
                family=family,
                sample_id=graph_file.stem,
                graph_path=str(graph_file),
                opcode_to_idx=opcode_to_idx,
                family_to_idx=family_to_idx,
            )

            torch.save(pyg_data, pt_cache_root / f"graph_{idx:06d}.pt")
            split_index[str(idx)] = split_map.get(graph_file.stem, "unknown")
            idx += 1

            del G
            del pyg_data

            if idx % 1000 == 0:
                gc.collect()
                print(f"Processed and cached {idx} graphs...")

    with open(split_index_path, "w") as f:
        json.dump(split_index, f)
    print(f"Saved split index for {len(split_index)} graphs.")

    return CachedPyGDataset(pt_cache_root), opcode_to_idx, family_to_idx

def save_embeddings_by_family(embeddings, metadata, output_root):
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    family_groups = defaultdict(list)
    for i, meta in enumerate(metadata):
        family_groups[meta["family"]].append(i)

    for family, indices in family_groups.items():
        save_path = output_root / f"{family}_embeddings.npz"
        np.savez(
            save_path,
            sample_ids=np.array([metadata[i]["sample_id"] for i in indices], dtype=object),
            graph_paths=np.array([metadata[i]["graph_path"] for i in indices], dtype=object),
            embeddings=embeddings[indices],
        )
        print(f"Saved {family}: {save_path}")
    

class DiskStreamingMalwareDataset(Dataset):
    def __init__(self, graph_root, vocab_path, family_to_idx_path):
        super().__init__(root=None, transform=None, pre_transform=None)
        
        self.graph_root = Path(graph_root)
        
        with open(vocab_path, 'r') as f:
            self.opcode_to_idx = json.load(f)
        with open(family_to_idx_path, 'r') as f:
            self.family_to_idx = json.load(f)
            
        self.samples = []
        for family_dir in [d for d in self.graph_root.iterdir() if d.is_dir()]:
            fam_name = family_dir.name
            fam_idx = self.family_to_idx[fam_name]
            
            for file_path in family_dir.glob("*.gpickle"):
                self.samples.append({
                    "path": file_path,
                    "family": fam_name,
                    "label": fam_idx,
                    "sample_id": file_path.stem
                })

    def len(self):
        return len(self.samples)

    def get(self, idx):

        sample = self.samples[idx]
        
        with open(sample["path"], "rb") as f:
            G = pickle.load(f)
            

        data = from_networkx(G)
        
     
        node_indices = [
            self.opcode_to_idx.get(G.nodes[n].get("feature", "<UNK>"), 0) 
            for n in G.nodes()
        ]
        
        data.x = torch.tensor(node_indices, dtype=torch.long).unsqueeze(1)
        data.y = torch.tensor([sample["label"]], dtype=torch.long)
        
        data.sample_id = sample["sample_id"]
        data.family = sample["family"]
        data.graph_path = str(sample["path"])
        
        return data

class CachedPyGDataset(Dataset):

    def __init__(self, pt_dir, split=None):
        pt_dir = Path(pt_dir)
        all_files = sorted(pt_dir.glob("*.pt"))

        if split is not None:
            split_index_path = pt_dir / "split_index.json"
            with open(split_index_path) as f:
                split_index = json.load(f)
            self.pt_files = [
                f for i, f in enumerate(all_files)
                if split_index.get(str(i)) == split
            ]
            print(f"CachedPyGDataset: {len(self.pt_files)} '{split}' graphs loaded.")
        else:
            self.pt_files = list(all_files)

    def __len__(self):
        return len(self.pt_files)

    def __getitem__(self, idx):
        return torch.load(self.pt_files[idx], weights_only=False)
