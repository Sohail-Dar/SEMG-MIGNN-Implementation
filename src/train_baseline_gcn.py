import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error
import dgl

from models import ReactionGCN
from datasets import get_dataloaders
from featurization import get_node_feature_dim

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    inspect_count = 0
    
    for graphs_list, node_feats_list, targets in loader:
        # DEBUG: Print structure of the first batch
        if inspect_count == 0:
            print("\n" + "="*60)
            print("DEBUG: Inspecting DataLoader output")
            print(f"Length of batch: {len(graphs_list)}")
            if len(graphs_list) > 0:
                item = graphs_list[0]
                print(f"Type of first item: {type(item)}")
                if isinstance(item, (list, tuple)):
                    print(f"Number of components in first item: {len(item)}")
                else:
                    print("ERROR: First item is NOT a list/tuple!")
            print("="*60 + "\n")
            inspect_count += 1

        targets = targets.to(device)
        batch_size = len(targets)
        if batch_size == 0:
            continue
            
        # Safety check
        if not isinstance(graphs_list[0], (list, tuple)):
            raise ValueError("DataLoader error: Expected list of graphs, got single object.")

        num_components = len(graphs_list[0])
        batched_graphs = []
        batched_feats = []
        
        for comp_idx in range(num_components):
            comp_graphs = [graphs_list[i][comp_idx] for i in range(batch_size)]
            comp_feats = [node_feats_list[i][comp_idx] for i in range(batch_size)]
            
            g_batch = dgl.batch(comp_graphs).to(device)
            f_batch = torch.cat(comp_feats, dim=0).to(device)
            
            batched_graphs.append(g_batch)
            batched_feats.append(f_batch)
        
        preds = model(batched_graphs, batched_feats)
        loss = criterion(preds, targets)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * len(targets)
        all_preds.extend(preds.detach().cpu().numpy())
        all_targets.extend(targets.cpu().numpy())
    
    avg_loss = total_loss / len(loader.dataset)
    rmse = np.sqrt(mean_squared_error(all_targets, all_preds))
    r2 = r2_score(all_targets, all_preds)
    return avg_loss, rmse, r2

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for graphs_list, node_feats_list, targets in loader:
            targets = targets.to(device)
            batch_size = len(targets)
            if batch_size == 0:
                continue
            
            num_components = len(graphs_list[0])
            batched_graphs = []
            batched_feats = []
            
            for comp_idx in range(num_components):
                comp_graphs = [graphs_list[i][comp_idx] for i in range(batch_size)]
                comp_feats = [node_feats_list[i][comp_idx] for i in range(batch_size)]
                
                g_batch = dgl.batch(comp_graphs).to(device)
                f_batch = torch.cat(comp_feats, dim=0).to(device)
                
                batched_graphs.append(g_batch)
                batched_feats.append(f_batch)
            
            preds = model(batched_graphs, batched_feats)
            loss = criterion(preds, targets)
            total_loss += loss.item() * len(targets)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    
    avg_loss = total_loss / len(loader.dataset)
    rmse = np.sqrt(mean_squared_error(all_targets, all_preds))
    r2 = r2_score(all_targets, all_preds)
    return avg_loss, rmse, r2

def main():
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {DEVICE}")
    
    ROOT = Path(__file__).resolve().parents[2]
    PROCESSED = Path(__file__).resolve().parents[1] / "processed"
    RESULTS = Path(__file__).resolve().parents[1] / "results"
    RESULTS.mkdir(exist_ok=True)
    
    DATASET_CONFIG = {
        "doyle": {
            "csv_path": ROOT / "Data" / "data1" / "data1.csv",
            "graph_cache": PROCESSED / "doyle_graph_cache.pkl",
            "components": ["Ligand", "Additive", "Base", "Aryl halide"],
            "target_col": "Output",
            "num_components": 4,
        },
        "denmark": {
            "csv_path": ROOT / "Data" / "data2" / "data2.csv",
            "graph_cache": PROCESSED / "denmark_graph_cache.pkl",
            "components": ["Catalyst", "Imine", "Thiol"],
            "target_col": "Output",
            "num_components": 3,
        }
    }
    
    dataset_name = "doyle"
    cfg = DATASET_CONFIG[dataset_name]
    
    print(f"\nTraining on {dataset_name} dataset")
    
    node_feat_dim = get_node_feature_dim()
    print(f"Node feature dimension: {node_feat_dim}")
    
    train_loader, val_loader, test_loader = get_dataloaders(
        csv_path=cfg["csv_path"],
        graph_cache_path=cfg["graph_cache"],
        components=cfg["components"],
        batch_size=32,
        train_ratio=0.8,
        random_seed=42
    )
    
    model = ReactionGCN(
        node_feat_dim=node_feat_dim,
        hidden_dim=128,
        num_layers=3,
        num_components=cfg["num_components"],
        dropout=0.1
    ).to(DEVICE)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
    
    num_epochs = 100
    best_val_rmse = float('inf')
    best_model_state = None
    
    print("\nStarting training...")
    print("-" * 80)
    
    for epoch in range(num_epochs):
        train_loss, train_rmse, train_r2 = train_epoch(model, train_loader, optimizer, criterion, DEVICE)
        val_loss, val_rmse, val_r2 = evaluate(model, val_loader, criterion, DEVICE)
        
        scheduler.step(val_loss)
        
        print(f"Epoch {epoch+1:3d} | Train RMSE: {train_rmse:6.3f} | Val RMSE: {val_rmse:6.3f} | Val R²: {val_r2:6.4f}")
        
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    test_loss, test_rmse, test_r2 = evaluate(model, test_loader, criterion, DEVICE)
    
    print("-" * 80)
    print(f"Best Val RMSE: {best_val_rmse:.4f}")
    print(f"Test RMSE: {test_rmse:.4f}")
    print(f"Test R²: {test_r2:.4f}")
    
    results_file = RESULTS / f"baseline_gcn_{dataset_name}_results.txt"
    with open(results_file, 'w') as f:
        f.write(f"Dataset: {dataset_name}\n")
        f.write(f"Best Val RMSE: {best_val_rmse:.4f}\n")
        f.write(f"Test RMSE: {test_rmse:.4f}\n")
        f.write(f"Test R²: {test_r2:.4f}\n")
    
    print(f"\nResults saved to: {results_file}")

if __name__ == "__main__":
    main()