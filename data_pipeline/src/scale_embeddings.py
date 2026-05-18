import os
import numpy as np
import glob
from sklearn.preprocessing import MinMaxScaler

from nlp.builders.common import iter_canonical_samples


def load_split_map():
    return {str(s["idx"]): s["split"] for s in iter_canonical_samples()}


def scale_embeddings(input_dir, output_subdir="scaled"):

    output_dir = os.path.join(input_dir, output_subdir)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    file_paths = glob.glob(os.path.join(input_dir, "*.npz"))
    if not file_paths:
        print("No .npz files found.")
        return

    split_map = load_split_map()
    scaler = MinMaxScaler(feature_range=(-1, 1))

    print("Fitting the MinMaxScaler on train-split embeddings...")
    for path in file_paths:
        with np.load(path, allow_pickle=True) as data_file:
            sample_ids = data_file["sample_ids"]
            embeddings = data_file["embeddings"]
            train_mask = np.array([split_map.get(str(sid)) == "train" for sid in sample_ids])
            if train_mask.any():
                scaler.partial_fit(embeddings[train_mask])

    print(f"Scaling and saving to {output_dir}...")
    for path in file_paths:
        with np.load(path, allow_pickle=True) as data_file:
            arrays_to_save = {}
            for key in data_file.files:
                if key == "embeddings":
                    arrays_to_save[key] = scaler.transform(data_file[key]).astype(np.float32)
                else:
                    arrays_to_save[key] = data_file[key]

            filename = os.path.basename(path)
            np.savez_compressed(os.path.join(output_dir, filename), **arrays_to_save)

    print("Normalization complete.")

if __name__ == "__main__":
    #scale_embeddings("graph/embeddings/graphsage/buckle")
    #scale_embeddings("graph/small_embeddings/graph2vec/freq")
    scale_embeddings("nlp/embeddings/word2vec/global")
    
