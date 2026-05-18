import csv
from pathlib import Path
import json
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from collections import Counter


MANIFEST_PATH     = Path('artifacts/manifest.csv')
OUTPUT_SPLIT_PATH = Path('artifacts/splits.json')
FAMILIY_TO_IDX    = Path('artifacts/family_to_idx.json')
OUTPUT_DIR_SEQ    = Path("canonical/sequences")

#SEEN = ["CeeInject", "Injector", "Obfuscator", "VBInject", "Vobfus", "Zbot"]
#family_names[family]=Path('preprocessing/family_name)
def retrieve_family_names(data_dir:str="preprocessing_data") -> dict:
    """
    Iterate through data directory and retrive a list of malware family sub directory names
    and the path to the data

    Args:
        data_dir (str): Path to the where data lives
    
    Returns:
        dict[str]: A dict where the key is the family name and the value is the path to the data
    """
    data_dir = Path(data_dir)
    malware_family_names = {}
    for family_dir in data_dir.iterdir():
        if family_dir.is_dir(): 
            malware_family_names[family_dir.name] = family_dir
    return malware_family_names

def create_manifest(family_names:dict, csv_file:str="preprocessing_data/00077.csv", ):
    """
    Reads in a data.csv and creates a manifiest using preprocessed families and thier paths

    Args:
        family_names (dict): dict where key is family name and values are path to the data
        csv_file           : Path to the csv file aka the data.csv
    Returns:
        None
    """
    #manifest_path='artifacts/small/manifest.csv'#TODO FIX
    manifest_path=str(MANIFEST_PATH)
    seen = set()
    with open(csv_file, mode='r', newline='') as infile, \
         open(manifest_path, mode='w', newline='') as outfile:

        reader = csv.reader(infile)
        writer = csv.writer(outfile)

        writer.writerow(['idx', 'family', 'file_path'])#header

        header = next(reader)#skip header line
        #file_name, orig_name, category, name, ID, Severity, Category
        for i, row in enumerate(reader):
            if row[3] in family_names.keys():
                family_name = row[3]
                if family_name not in seen:
                    print(family_name)
                    seen.add(family_name)
                id = f"{family_name}_{i:06}"
                file_name = row[0]+".txt"
                file_path = family_names[family_name]/file_name
                writer.writerow([id, family_name, file_path])

def create_family_idx(family_names:dict, file_path:str='artifacts/family_to_idx.json'):
    """
    Creates json file with unique ids (one-hot-encoding)

    Args:
        family_names (dict): dict where key is family name and values are path to the data
        file_path           : Path output json file
    Returns:
        None
    """
    data = {}
    for idx, family in enumerate(family_names.keys()):
        data[family] = idx
    with open(file_path, 'w') as f:
        json.dump(data, f)

def build_splits(manifest_path:Path, output_path:Path, train_size:float=0.7, 
                val_size:float=0.15, test_size:float=0.15, random_state:int=42)->None:
    """
    Creates data splits using the manifest 
    I am to lazy to write the args lol go back and do later
    """

    if abs(train_size + val_size + test_size - 1.0) > 1e-8:
        raise ValueError("train_size + val_size + test_size must equal 1.0")

    df = pd.read_csv(manifest_path)
    train_df, temp_df = train_test_split(
                        df,
                        test_size=(1.0-train_size),
                        stratify=df['family'],
                        random_state=random_state,
    )
    val_fraction_of_temp = val_size / (val_size + test_size)
    val_df, test_df = train_test_split(
                        temp_df,
                        test_size=(1.0-val_fraction_of_temp),
                        stratify=temp_df['family'],
                        random_state=random_state,
    )
    split_dict = {
        "train": train_df["idx"].tolist(),
        "val": val_df["idx"].tolist(),
        "test": test_df["idx"].tolist(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(split_dict, f)
    
    '''
    incase want to switch to csv I might do it
    split_df = pd.concat([
    train_df.assign(split="train"),
    val_df.assign(split="val"),
    test_df.assign(split="test"),
    ])[["sample_id", "split"]]

    split_df.to_csv("artifacts/splits.csv", index=False)
    '''

    print(f"Saved splits to: {output_path}")
    print(f"Train: {len(split_dict['train'])}")
    print(f"Val:   {len(split_dict['val'])}")
    print(f"Test:  {len(split_dict['test'])}")

#Tokens = Opcodes
def load_tokens_from_file(file_path:Path) -> list[str]:
    '''
    Helper function for serialize sequence
    '''
    tokens = []
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                tokens.append(line)
    return tokens

def build_split_lookup(splits_dict):
    '''
    Helper function for serialize sequence
    '''
    lookup = {}
    for split_name, sample_ids in splits_dict.items():
        for sample_id in sample_ids:
            lookup[str(sample_id)] = split_name
    return lookup

def serialize_sequences(sequence_dir:Path):
    sequence_dir.mkdir(parents=True, exist_ok=True)
    manifest_df = pd.read_csv(MANIFEST_PATH)

    with open(FAMILIY_TO_IDX, 'r') as f:
        family_to_idx = json.load(f)

    with open(OUTPUT_SPLIT_PATH, 'r') as f:
        splits = json.load(f)

    split_lookup = build_split_lookup(splits)
    total = len(manifest_df)
    for i, row in manifest_df.iterrows():
        sample_id = str(row['idx'])
        family    = row['family']
        file_path = Path(row['file_path'])

        if not file_path.exists():
            #print(f"FILE PATH NOT FOUND: {file_path}")#remeber had to cut out some for memory
            continue
        tokens = load_tokens_from_file(file_path)
        if not tokens:
            print(f"EMPTY TOKEN SEQUENCE: {file_path}")
            break
        sample_obj = {
            "idx": sample_id,
            "family": family,
            "family_idx": family_to_idx[family],
            "split": split_lookup.get(sample_id,"unknown"),
            "file_path": str(file_path),
            "tokens": tokens,
            "length":len(tokens),
            "token_counts":Counter(tokens)
        }
        save_path = sequence_dir/f"{sample_id}.pkl"
        with open(save_path, 'wb') as f:
            pickle.dump(sample_obj, f)

        if (i + 1) % 500 == 0 or (i + 1) == total:
            print(f"Processed {i + 1}/{total}")
    print(f"FINISHED SERELIZING ")     
        

#len should be 11 is using SEEN
if __name__ == '__main__':
    family_names = retrieve_family_names()
    print(len(family_names))
    create_manifest(family_names=family_names)
    create_family_idx(family_names=family_names)
    build_splits(manifest_path=MANIFEST_PATH, output_path=OUTPUT_SPLIT_PATH)
    serialize_sequences(OUTPUT_DIR_SEQ)
    
