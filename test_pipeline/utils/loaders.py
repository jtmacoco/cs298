import numpy as np
import torch

def retrieve_embeddings(DIR):
    all_emb = {}
    for file in DIR.iterdir():
        if file.is_file() and file.suffix == ".npz":
            with np.load(file, allow_pickle=True) as data:
                if 'embeddings' in data:
                    embedding = data['embeddings']
                    family_name = file.stem 
                    all_emb[family_name] = embedding
                else:
                    print(f"Warning: No 'embeddings' key found in {file.name}")
                    
    return all_emb

def retrieve_real_dataset(directory, family_idx):
    all_family_embeddings = retrieve_embeddings(directory)
    all_embeddings = []
    all_labels = []
    
    try:
        for family_name, label_idx in family_idx.items():
            family_key = f"{family_name}_embeddings"
            
            if family_key in all_family_embeddings:
                family_emb = all_family_embeddings[family_key]
                
                family_labels = np.full(family_emb.shape[0], label_idx)
                
                all_embeddings.append(family_emb)
                all_labels.append(family_labels)
            else:
                print(f"Warning: {family_key} not found in retrieved embeddings.")

        combined_embeddings = np.concatenate(all_embeddings, axis=0)
        combined_labels = np.concatenate(all_labels, axis=0)

        embeddings_tensors = torch.tensor(combined_embeddings, dtype=torch.float32)
        labels_tensors = torch.tensor(combined_labels, dtype=torch.long)
        return embeddings_tensors, labels_tensors
    except Exception as e:
        print(f"error in retriveing dataset:{e} ")


