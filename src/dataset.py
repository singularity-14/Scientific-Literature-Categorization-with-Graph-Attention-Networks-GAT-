import os
from torch_geometric.datasets import Planetoid
import torch_geometric.transforms as T

def load_cora_dataset(root_dir='data/Cora'):
    """
    Downloads (if not present) and loads the Cora dataset.
    Uses transforms to normalize node features.
    """
    os.makedirs(root_dir, exist_ok=True)
    dataset = Planetoid(
        root=root_dir, 
        name='Cora', 
        transform=T.NormalizeFeatures()
    )
    return dataset

if __name__ == "__main__":
    dataset = load_cora_dataset(root_dir='../data/Cora')
    print(f"Dataset: {dataset}:")
    print("======================")
    print(f"Number of graphs: {len(dataset)}")
    print(f"Number of features: {dataset.num_features}")
    print(f"Number of classes: {dataset.num_classes}")

    data = dataset[0]
    print(f"Number of nodes: {data.num_nodes}")
    print(f"Number of edges: {data.num_edges}")
    print(f"Average node degree: {data.num_edges / data.num_nodes:.2f}")
    print(f"Has isolated nodes: {data.has_isolated_nodes()}")
    print(f"Has self-loops: {data.has_self_loops()}")
    print(f"Is undirected: {data.is_undirected()}")
