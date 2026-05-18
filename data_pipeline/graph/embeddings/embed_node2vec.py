import gc
import sys
import argparse
import pickle
from pathlib import Path
from collections import defaultdict, namedtuple

import numpy as np
import networkx as nx
import torch
from torch_geometric.utils import from_networkx
from torch_geometric.nn import Node2Vec

GraphMeta = namedtuple("GraphMeta", ["sample_id", "family", "graph_path"])


DIMENSIONS = 104
WALK_NUMBER = 10
WALK_LENGTH = 20
WINDOW_SIZE = 5
EPOCHS = 1 

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def iter_and_prepare_graphs(graph_root):
    graph_root = Path(graph_root)
    family_dirs = [d for d in graph_root.iterdir() if d.is_dir()]

    for family_dir in sorted(family_dirs):
        family = sys.intern(family_dir.name)
        
        for graph_file in sorted(family_dir.glob("*.gpickle")):
            with open(graph_file, "rb") as f:
                G = pickle.load(f)

            G2 = nx.Graph()
            G2.add_nodes_from(range(len(G.nodes())))
            mapping = {node: idx for idx, node in enumerate(G.nodes())}
            G2.add_edges_from((mapping[u], mapping[v]) for u, v in G.edges())
            del G 

            yield G2, GraphMeta(sample_id=graph_file.stem, family=family, graph_path=str(graph_file))

def save_embeddings_by_family(embeddings, metadata, output_root):
    output_root.mkdir(parents=True, exist_ok=True)
    family_indices = defaultdict(list)
    for i, meta in enumerate(metadata):
        family_indices[meta.family].append(i)

    for fam, indices in family_indices.items():
        save_path = output_root / f"{fam}_embeddings.npz"
        np.savez(
            save_path,
            sample_ids=np.array([metadata[i].sample_id for i in indices], dtype=object),
            graph_paths=np.array([metadata[i].graph_path for i in indices], dtype=object),
            embeddings=embeddings[indices], 
        )
        print(f"Saved {fam}: {save_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("graph_type", choices=["freq", "prob", "buckle"],
                        help="Graph type to embed (freq, prob, or buckle)")
    args = parser.parse_args()

    graph_root  = Path(f"graph/graphs/{args.graph_type}")
    output_root = Path(f"graph/embeddings/node2vec/{args.graph_type}")

    graph_embeddings = []
    metadata = []

    print(f"Running on device: {DEVICE}")

    for idx, (G, meta) in enumerate(iter_and_prepare_graphs(graph_root)):
        
        pyg_data = from_networkx(G)
        
        model = Node2Vec(
            pyg_data.edge_index,
            embedding_dim=DIMENSIONS,
            walk_length=WALK_LENGTH,
            context_size=WINDOW_SIZE,
            walks_per_node=WALK_NUMBER,
            num_negative_samples=1,
            p=1.0, 
            q=1.0,
            sparse=True
        ).to(DEVICE)

        loader = model.loader(batch_size=128, shuffle=True)
        optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=0.01)

        model.train()
        for epoch in range(EPOCHS):
            for pos_rw, neg_rw in loader:
                optimizer.zero_grad()
                loss = model.loss(pos_rw.to(DEVICE), neg_rw.to(DEVICE))
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            node_embeddings = model().cpu().numpy() 
            
        if node_embeddings.shape[0] == 0:
            graph_emb = np.zeros(node_embeddings.shape[1], dtype=np.float32)
        else:
            graph_emb = node_embeddings.mean(axis=0)

        graph_embeddings.append(graph_emb)
        metadata.append(meta)

        del pyg_data
        del model
        del loader
        del optimizer
        del node_embeddings
        
        if (idx + 1) % 50 == 0:
            torch.cuda.empty_cache() 
            gc.collect()
            print(f"Embedded {idx + 1} graphs via GPU")

    graph_embeddings = np.stack(graph_embeddings)
    save_embeddings_by_family(graph_embeddings, metadata, output_root)

if __name__ == "__main__":
    main()