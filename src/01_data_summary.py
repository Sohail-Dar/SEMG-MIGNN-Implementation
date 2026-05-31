import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATASETS = {
    "doyle": {
        "path": ROOT / "Data" / "data1" / "data1.csv",
        "components": ["Ligand", "Additive", "Base", "Aryl halide"],
        "target": "Output",
    },
    "denmark": {
        "path": ROOT / "Data" / "data2" / "data2.csv",
        "components": ["Catalyst", "Imine", "Thiol"],
        "target": "Output",
    },
}

for name, cfg in DATASETS.items():
    print("=" * 100)
    print("Dataset:", name)
    print("Path:", cfg["path"])

    df = pd.read_csv(cfg["path"])

    print("Shape:", df.shape)
    print("Columns:", list(df.columns))

    print("\nTarget statistics:")
    print(df[cfg["target"]].describe())

    print("\nUnique molecules by component:")
    for col in cfg["components"]:
        print(f"{col}: {df[col].nunique()} unique molecules")

    print("\nFirst 5 rows:")
    print(df.head().to_string())