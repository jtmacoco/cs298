from pathlib import Path
from graph.builders.common import iter_canonical_samples, build_probability_graphs, save_graph, _DEVICE

OUTPUT_ROOT = Path("graph/graphs")
#OUTPUT_ROOT = Path("graph/graphs")
WINDOW_SIZE = 1
#SEEN = ["CeeInject", "Injector", "Obfuscator", "VBInject", "Vobfus", "Zbot"]
def main():
    print(f"Using device: {_DEVICE}")
    total = 0
    for sample in iter_canonical_samples():
        sample_id = sample["idx"]
        family    = sample["family"]
        tokens    = sample["tokens"]
        
        G = build_probability_graphs(tokens, window_size=WINDOW_SIZE)
        save_path = save_graph(G, OUTPUT_ROOT, "prob", family, sample_id)

        total +=1
        if total % 500 == 0:
            print(f"Built {total} probability graphs ... latest: {save_path}")
    print(f"Done. Built {total} probability graphs")

if __name__ == "__main__":
    main()
