from pathlib import Path
from sklearn.model_selection import train_test_split
import csv
import pandas as pd
import shutil
import json
import os
import pefile
from collections import Counter, defaultdict
from itertools import islice

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DIR = Path("../data/v077_clean")
PREPROCESSING_DIR = Path("../data/preeprocessing_data")
TOP_20 = ['Lamechi.B','Toga!rfn','FakeRean','Expiro.BK','Small','Systex.A','Injector','Allaple.A','Startpage','OnLineGames','Enterak.A','Beebone','Winwebsec','VBInject','Delf','Vundo','Obfuscator','Diplugem','Zbot']
SEEN = ["CeeInject", "Injector", "Obfuscator", "VBInject", "Vobfus", "Zbot"]
SMALL = ["Gatak", "Ramnit.P", "Rimecud", "Rumish.B", "Vundo.HIZ"]
def getInfo():
    malware_data = {}
    for malware_fam in DIR.iterdir():
        if malware_fam.is_dir():
            count = sum(1 for file in malware_fam.iterdir() if file.is_file())
            malware_data[malware_fam.name] = (malware_fam,count)
    return malware_data

def filter_malware_by_size(malware_data):
    filtered_data = {}
    for family, info in malware_data.items():
        if 50 < info[1] < 150:
            filtered_data[family] = info
    return filtered_data

def filter_malware_data(malware_data, families):
    filtered_data = {}
    for family, info in malware_data.items():
        if family in families:
            filtered_data[family] = info
        
    return filtered_data

def get_category_family_dict(csv_file: str="../data/00077.csv", min_samples: int = 500):
    df = pd.read_csv(Path(csv_file))
    
    counts = df.groupby(['category', 'name']).size().reset_index(name='count')
    
    large_families = counts[counts['count'] >= min_samples]
    
    result_dict = large_families.groupby('category')['name'].apply(list).to_dict()
    
    return result_dict
    

def copy_limited_files(source_dir, dest_dir, max_files=1000):
    count = 0
    for root, dirs, files in os.walk(source_dir):
        rel_path = os.path.relpath(root, source_dir)
        dest_root = os.path.join(dest_dir, rel_path)
        os.makedirs(dest_root, exist_ok=True)

        for file in files:
            if count >= max_files:
                print(f"Reached limit of {max_files} files. Stopping.")
                return

            src_file = os.path.join(root, file)
            dst_file = os.path.join(dest_root, file)

            shutil.copy2(src_file, dst_file)
            count += 1

def create_dir(data,base_dest="../data/preprocessing_data/"):
    os.makedirs(base_dest,exist_ok=True)
    print(len(data))
    for name, info in data.items():
        source_dir = info[0]#path
        count = info[1]
        dest_dir = os.path.join(base_dest, os.path.basename(source_dir))
        print("name",name)
        try:
            if count > 1000:
                copy_limited_files(source_dir,dest_dir)
            else:
                shutil.copytree(source_dir,dest_dir,dirs_exist_ok=True)
        except FileNotFoundError:
            print(f"Error: Source file '{source_file}' not found.")
        except Exception as e:
            print(f"An error occurred: {e}")
        
def split_data():
    rows = []
    for fam in PREPROCESSING_DIR.iterdir():
        if not fam.is_dir(): continue
        for f in fam.glob("*.txt"):
            rows.append({"id":f.stem,"path":str(f),"label":fam.name})
    df = pd.DataFrame(rows)
    train, test = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)
    train, val  = train_test_split(train, test_size=0.125, stratify=train["label"], random_state=42)  # ~70/15/15
    Path("../splits").mkdir(exist_ok=True)
    train.to_csv("../splits/train.csv", index=False)
    val.to_csv("../splits/val.csv", index=False)
    test.to_csv("../splits/test.csv", index=False)
    print(df["label"].value_counts())
    print("Saved splits: train/val/test sizes:", len(train), len(val), len(test))

def get_top_similar_families(family_dict: dict, data_dir: str, samples_to_check: int = 5, top_n: int = 10):

    base_path = Path(data_dir)
    family_texts = []
    family_metadata = []
    
    print("Reading text files and building family profiles...")
    
    for category, families in family_dict.items():
        for family in families:
            family_dir = base_path / family
            
            if not family_dir.exists():
                print(f"  [!] Skipping {family}: Directory not found.")
                continue
            
            txt_files = list(family_dir.glob("*.txt"))[:samples_to_check]
            if not txt_files:
                continue
                
            combinGed_text = ""
            for txt_path in txt_files:
                with open(txt_path, 'r', encoding='utf-8', errors='ignore') as f:
                        combined_text += f.read() + " "
                    
            family_texts.append(combined_text)
            family_metadata.append({"family": family, "category": category})

    if not family_texts:
        return "No text files found to process."

    print("Calculating proxy cosine similarities...")

    vectorizer = TfidfVectorizer(max_features=10000)
    tfidf_matrix = vectorizer.fit_transform(family_texts)

    cos_sim_matrix = cosine_similarity(tfidf_matrix)

    all_pairs = []
    num_families = len(family_metadata)
    
    for i in range(num_families):
        for j in range(i + 1, num_families): 
            score = cos_sim_matrix[i, j]
            all_pairs.append({
                "family_1": family_metadata[i]["family"],
                "cat_1": family_metadata[i]["category"],
                "family_2": family_metadata[j]["family"],
                "cat_2": family_metadata[j]["category"],
                "similarity_score": round(score, 4) 
            })

    all_pairs.sort(key=lambda x: x["similarity_score"], reverse=True)
    
    return all_pairs[:top_n]

def extract_unique_families(similarity_results: list) -> list:

    unique_families = set()
    
    for pair in similarity_results:
        unique_families.add(pair['family_1'])
        unique_families.add(pair['family_2'])
        
    return sorted(list(unique_families))

if __name__ == '__main__':
    data = getInfo()
    filter_data = filter_malware_data(malware_data=data, families=TOP_20)
    print(filter_data,len(filter_data))
