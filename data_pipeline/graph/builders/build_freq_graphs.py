from pathlib import Path
from graph.builders.common import iter_canonical_samples, build_frequency_graph, save_graph, _DEVICE

OUTPUT_ROOT = Path("graph/graphs")
WINDOW_SIZE = 1
#SEEN = ["CeeInject", "Injector", "Obfuscator", "VBInject", "Vobfus", "Zbot"]
def main():
    print(f"Using device: {_DEVICE}")
    total = 0
    #skipped = set()
    for sample in iter_canonical_samples():
        sample_id = sample["idx"]
        family    = sample["family"]
        tokens    = sample["tokens"]
        #if family in SEEN:#Remove later this is just to save some time
        #    skipped.add(family)
        #    continue

        G = build_frequency_graph(tokens, window_size=WINDOW_SIZE)
        save_path = save_graph(G, OUTPUT_ROOT, "freq", family, sample_id)

        total +=1
        if total % 500 == 0:
            print(f"Built {total} frequency graphs ... latest: {save_path}")
    print(f"Done. Built {total} frequency graphs")

if __name__ == "__main__":
    main()


