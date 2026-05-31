import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
import dgl.nn as dglnn

class GraphConvNet(nn.Module):
    """
    Fixed: Returns (Batch, Hidden_Dim), not (Batch, 1).
    """
    def __init__(self, node_feat_dim, hidden_dim=128, num_layers=3, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(node_feat_dim, hidden_dim)
        self.conv_layers = nn.ModuleList()
        for i in range(num_layers):
            self.conv_layers.append(
                dglnn.GraphConv(hidden_dim, hidden_dim, norm='both', activation=F.relu)
            )
        self.dropout = nn.Dropout(dropout)
        # REMOVED: self.output_layer
    
    def forward(self, g, node_feat):
        h = self.input_proj(node_feat)
        h = self.dropout(h)
        for conv in self.conv_layers:
            h = conv(g, h)
            h = self.dropout(h)
        
        with g.local_scope():
            g.ndata['h'] = h
            hg = dgl.mean_nodes(g, 'h')
        
        # hg is (Batch, Hidden_Dim)
        return hg

class ReactionGCN(nn.Module):
    def __init__(self, node_feat_dim, hidden_dim=128, num_layers=3, 
                 num_components=4, dropout=0.1):
        super().__init__()
        self.num_components = num_components
        self.hidden_dim = hidden_dim
        self.reaction_feat_dim = hidden_dim * num_components
        
        self.mol_encoder = GraphConvNet(
            node_feat_dim=node_feat_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout
        )
        
        self.fc1 = nn.Linear(self.reaction_feat_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc3 = nn.Linear(hidden_dim // 2, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, graphs_list, node_feats_list):
        mol_embeddings = []
        for g, feat in zip(graphs_list, node_feats_list):
            emb = self.mol_encoder(g, feat)
            # Ensure 2D just in case
            if emb.dim() == 1:
                emb = emb.unsqueeze(0)
            mol_embeddings.append(emb)
        
        reaction_feat = torch.cat(mol_embeddings, dim=1)
        
        # Debug check
        if reaction_feat.shape[1] != self.reaction_feat_dim:
            raise ValueError(f"Shape mismatch! Expected {self.reaction_feat_dim}, got {reaction_feat.shape[1]}")

        x = self.fc1(reaction_feat)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.dropout(x)
        out = self.fc3(x)
        return out.squeeze(-1)