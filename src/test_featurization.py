from featurization import smiles_to_dgl_graph, get_node_feature_dim

examples = [
    "CCO",
    "ClC1=NC=CC=C1",
    "CCS",
]

print("Node feature dim:", get_node_feature_dim())

for smi in examples:
    g = smiles_to_dgl_graph(smi)

    print("=" * 60)
    print("SMILES:", smi)
    print("Number of nodes:", g.num_nodes())
    print("Number of edges:", g.num_edges())
    print("Node feature shape:", g.ndata["h"].shape)
    print("Edge feature shape:", g.edata["e"].shape)