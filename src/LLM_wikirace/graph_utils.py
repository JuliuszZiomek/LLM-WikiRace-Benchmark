import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from collections import Counter


def sparsify(edge_list, id_to_title):

    # 1. Sort by source
    edge_list = edge_list[edge_list[:, 0].argsort()]
    # 2. Get max node ID
    num_nodes = max(map(int, id_to_title)) + 1
    # 3. Compute row_ptr using bincount
    counts = np.bincount(edge_list[:, 0], minlength=num_nodes)
    row_ptr = np.concatenate([[0], np.cumsum(counts)])
    # 4. col_indices is just the destinations
    col_indices = edge_list[:, 1].astype(np.int32)
    return col_indices, row_ptr        


def find_scc_from_csr(col_indices, row_ptr):
    # Build the CSR matrix from row_ptr and col_indices
    data = np.ones_like(col_indices, dtype=np.int8)
    num_nodes = len(row_ptr) - 1  # row_ptr has one more element than the number of nodes
    adj_matrix = csr_matrix((data, col_indices, row_ptr), shape=(num_nodes, num_nodes))

    # Compute SCCs
    n_components, labels = connected_components(adj_matrix, directed=True, connection='strong')
    labels_counter = Counter(labels)

    return n_components, labels, labels_counter

def extract_top_scc(edges, id_to_title):
    col_indices, row_ptr = sparsify(edges, id_to_title)
    n_components, labels, labels_counter = find_scc_from_csr(col_indices, row_ptr)
    print("Finding strongly connected components (SCCs) in the graph...")
    print(f"Number of strongly connected components: {n_components}")
    print(f"Labels (SCC sizes): {labels_counter.most_common(10)}")
    
    # Filter edges based on the most common label
    most_common_label = labels_counter.most_common(1)[0][0]
    mask = (labels[edges[:, 0]] == most_common_label) & \
           (labels[edges[:, 1]] == most_common_label)
    filtered_edges = edges[mask]
    print(f"Filtered graph has {len(filtered_edges)} edges.")
    
    # Create a filtered id_to_title dictionary
    filtered_id_to_title = {
        page_id: title
        for page_id, title in id_to_title.items()
        if int(page_id) < len(row_ptr) and labels[int(page_id)] == most_common_label
    }

    # Find the most common label
    most_common_label = labels_counter.most_common(1)[0][0]
    
    return filtered_edges, filtered_id_to_title
