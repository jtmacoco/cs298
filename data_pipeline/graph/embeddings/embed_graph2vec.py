import gc
import argparse
from pathlib import Path
import numpy as np
from karateclub import Graph2Vec
import sys
import pickle
import networkx as nx
from collections import defaultdict, namedtuple

from nlp.builders.common import iter_canonical_samples


GraphMeta = namedtuple("GraphMeta", ["sample_id", "family", "graph_path"])

DIMENSIONS = 104
WL_ITERATIONS = 2
EPOCHS = 20
MIN_COUNT = 1
SEED = 42

#FAMILY_TO_IDX={"Hotbar": 0, "Obfuscator": 1, "Injector": 2, "Ramnit.V": 3, "Ramnit.X": 4, "FakeRean": 5, "CeeInject": 6, "Nagram!rfn": 7, "Rimod!gmb": 8, "Zbot": 9}
def iter_and_prepare_graphs(graph_root):

    graph_root = Path(graph_root)
    family_dirs = [d for d in graph_root.iterdir() if d.is_dir()]

    for family_dir in sorted(family_dirs):
        family = sys.intern(family_dir.name) 
        
        for graph_file in sorted(family_dir.glob("*.gpickle")):
            
            with open(graph_file, "rb") as f:
                G = pickle.load(f)

         
            G2 = nx.Graph()
            mapping = {}
            
         
            for idx, original_node in enumerate(G.nodes()):
                mapping[original_node] = idx
                feat_val = G.nodes[original_node].get("feature", str(original_node))
                G2.add_node(idx, feature=sys.intern(str(feat_val)))
            
            G2.add_edges_from((mapping[u], mapping[v]) for u, v in G.edges())

            del G 

            yield G2, GraphMeta(
                sample_id=graph_file.stem,
                family=family,
                graph_path=str(graph_file),
            )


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


def load_split_map():
    return {str(s["idx"]): s["split"] for s in iter_canonical_samples()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("graph_type", choices=["freq", "prob", "buckle"],
                        help="Graph type to embed (freq, prob, or buckle)")
    args = parser.parse_args()

    graph_root  = Path(f"graph/graphs/{args.graph_type}")
    output_root = Path(f"graph/embeddings/graph2vec/{args.graph_type}")

    split_map = load_split_map()

    train_graphs = []
    all_graphs = []
    all_metadata = []

    for G, meta in iter_and_prepare_graphs(graph_root):
        all_graphs.append(G)
        all_metadata.append(meta)
        if split_map.get(meta.sample_id) == "train":
            train_graphs.append(G)

    print(f"Loaded {len(all_graphs)} total graphs, {len(train_graphs)} train graphs from {graph_root}")

    model = Graph2Vec(
        dimensions=DIMENSIONS,
        wl_iterations=WL_ITERATIONS,
        attributed=True,
        epochs=EPOCHS,
        min_count=MIN_COUNT,
        seed=SEED,
    )

    model.fit(train_graphs)
    del train_graphs
    gc.collect()

    embeddings = model.infer(all_graphs)
    del all_graphs
    gc.collect()

    save_embeddings_by_family(embeddings, all_metadata, output_root)

    del embeddings
    gc.collect()

if __name__ == "__main__":
    main()
