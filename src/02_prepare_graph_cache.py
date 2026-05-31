import pickle
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from featurization import smiles_to_dgl_graph


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1] / "processed"
OUT.mkdir(exist_ok=True)


DATASETS = {
    "doyle": {
        "path": ROOT / "Data" / "data1" / "data1.csv",
        "components": ["Ligand", "Additive", "Base", "Aryl halide"],
    },
    "denmark": {
        "path": ROOT / "Data" / "data2" / "data2.csv",
        "components": ["Catalyst", "Imine", "Thiol"],
    },
}


for name, cfg in DATASETS.items():
    print("=" * 100)
    print("Preparing graph cache for:", name)
    print("Data path:", cfg["path"])

    df = pd.read_csv(cfg["path"])

    smiles_set = set()
    for col in cfg["components"]:
        smiles_set.update(df[col].astype(str).tolist())

    smiles_list = sorted(smiles_set)

    print("Number of unique SMILES:", len(smiles_list))

    graph_cache = {}
    failed = []

    for smi in tqdm(smiles_list):
        try:
            graph_cache[smi] = smiles_to_dgl_graph(smi)
        except Exception as e:
            failed.append((smi, str(e)))

    out_path = OUT / f"{name}_graph_cache.pkl"

    with open(out_path, "wb") as f:
        pickle.dump(graph_cache, f)

    print("Saved graph cache:", out_path)
    print("Successful molecules:", len(graph_cache))
    print("Failed molecules:", len(failed))

    if failed:
        fail_path = OUT / f"{name}_failed_smiles.txt"
        with open(fail_path, "w", encoding="utf-8") as f:
            for smi, err in failed:
                f.write(f"{smi}\t{err}\n")

        print("Failed SMILES saved to:", fail_path)

print("Done.")