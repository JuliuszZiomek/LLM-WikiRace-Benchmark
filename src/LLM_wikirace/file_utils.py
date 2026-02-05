import gzip
import os
import shutil
import numpy as np
import requests
from tqdm import tqdm


def get_free_space_gb(path="."):
    """Return free space in GB for the disk containing `path`."""
    total, used, free = shutil.disk_usage(path)
    return free / (2**30)

def download_file(url, out_path):
    if os.path.exists(out_path):
        print(f"File already exists: {out_path}")
        return
    print(f"Downloading {url} ...")
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    with open(out_path, "wb") as f, tqdm(
        total=total_size, unit="B", unit_scale=True, desc=os.path.basename(out_path)
    ) as pbar:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))

def save_graph(edges, out_path):
    
    print(f"Saving graph with {len(edges)} edges to {out_path} ...")
    edges_arr = np.array(edges, dtype=np.int32)
    np.savez_compressed(out_path, edges=edges_arr)
    print("Done saving graph.")

def load_graph(out_path):
    
    print(f"Loading graph from {out_path} ...")
    if not os.path.exists(out_path):
        raise FileNotFoundError(f"Graph file not found: {out_path}")
    data = np.load(out_path, allow_pickle=True)
    return data
    
def save_page_map(page_map, id_to_title_path):
    print(f"Saving page map with {len(page_map)} entries to {id_to_title_path} ...")
    id_to_title = page_map
    
    # save both dictonaries as json
    import json
    with gzip.open(id_to_title_path, 'wt', encoding='utf-8') as f:
        json.dump(id_to_title, f, ensure_ascii=False, indent=4)
        
def save_crs_graph(col_indices, row_ptr, out_path):
    
    print(f"Saving CRS graph with {len(col_indices)} edges to {out_path} ...")
    np.savez_compressed(out_path, col_indices=col_indices, row_ptr=row_ptr)

def load_page_map(id_to_title_path):
    import json
    print(f"Loading page map from {id_to_title_path} ...")
    with gzip.open(id_to_title_path, 'rt', encoding='utf-8') as f:
        id_to_title = json.load(f)
    return id_to_title