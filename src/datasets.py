import pickle
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path


class ReactionDataset(Dataset):
    """
    Dataset for reaction yield/selectivity prediction.
    
    Each sample contains:
    - Multiple molecular graphs (one per reaction component)
    - Target value (yield or ΔΔG)
    """
    
    def __init__(self, csv_path, graph_cache_path, components, target_col='Output'):
        import pandas as pd
        
        self.df = pd.read_csv(csv_path)
        self.components = components
        self.target_col = target_col
        
        # Load graph cache
        with open(graph_cache_path, 'rb') as f:
            self.graph_cache = pickle.load(f)
        
        print(f"Loaded {len(self.graph_cache)} molecules from cache")
        print(f"Dataset size: {len(self.df)} reactions")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        graphs_list = []
        node_feats_list = []
        
        # Get graph for each component
        for comp in self.components:
            smi = str(row[comp])
            if smi not in self.graph_cache:
                raise ValueError(f"SMILES '{smi}' not found in cache")
            
            g = self.graph_cache[smi]
            graphs_list.append(g)
            node_feats_list.append(g.ndata['h'])
        
        # Get target value
        target = float(row[self.target_col])
        
        return graphs_list, node_feats_list, torch.tensor(target, dtype=torch.float32)


def collate_fn(batch):
    """
    Custom collate function to batch multiple graphs.
    """
    graphs_batch = []
    node_feats_batch = []
    targets = []
    
    for graphs_list, node_feats_list, target in batch:
        graphs_batch.append(graphs_list)
        node_feats_batch.append(node_feats_list)
        targets.append(target)
    
    # Stack targets
    targets = torch.stack(targets)
    
    return graphs_batch, node_feats_batch, targets


def get_dataloaders(csv_path, graph_cache_path, components, 
                    batch_size=32, train_ratio=0.8, random_seed=42):
    """
    Create train/val/test dataloaders with random split.
    """
    import numpy as np
    from sklearn.model_selection import train_test_split
    
    dataset = ReactionDataset(csv_path, graph_cache_path, components)
    
    # Random split
    indices = list(range(len(dataset)))
    train_indices, temp_indices = train_test_split(
        indices, train_size=train_ratio, random_state=random_seed
    )
    val_indices, test_indices = train_test_split(
        temp_indices, train_size=0.5, random_state=random_seed
    )
    
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, val_indices)
    test_dataset = torch.utils.data.Subset(dataset, test_indices)
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        collate_fn=collate_fn, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, 
        collate_fn=collate_fn, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, 
        collate_fn=collate_fn, num_workers=0
    )
    
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    
    return train_loader, val_loader, test_loader