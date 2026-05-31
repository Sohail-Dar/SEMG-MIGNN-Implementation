import numpy as np
import torch
import dgl
from rdkit import Chem


ATOM_LIST = [
    1,   # H
    5,   # B
    6,   # C
    7,   # N
    8,   # O
    9,   # F
    15,  # P
    16,  # S
    17,  # Cl
    35,  # Br
    53,  # I
]

HYBRIDIZATION_LIST = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]

BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]


def one_hot(value, choices):
    """
    One-hot encoding with an extra 'unknown' category.
    """
    return [int(value == c) for c in choices] + [int(value not in choices)]


def atom_features(atom):
    """
    Baseline molecular graph node features.

    These are not SEMG steric/electronic features.
    They are conventional atom descriptors similar to common molecular GNN inputs.
    """
    feats = []

    # Atom identity
    feats += one_hot(atom.GetAtomicNum(), ATOM_LIST)

    # Local topology
    feats += one_hot(atom.GetDegree(), [0, 1, 2, 3, 4, 5, 6])

    # Charge
    feats += one_hot(atom.GetFormalCharge(), [-2, -1, 0, 1, 2])

    # Hybridization
    feats += one_hot(atom.GetHybridization(), HYBRIDIZATION_LIST)

    # Aromaticity and ring
    feats.append(int(atom.GetIsAromatic()))
    feats.append(int(atom.IsInRing()))

    # Hydrogen count
    feats += one_hot(atom.GetTotalNumHs(), [0, 1, 2, 3, 4])

    # Chirality
    feats += one_hot(
        atom.GetChiralTag(),
        [
            Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
            Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
            Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
        ],
    )

    return np.array(feats, dtype=np.float32)


def bond_features(bond):
    """
    Bond features.
    Current baseline model mainly uses node features.
    Edge features are stored for future extension.
    """
    feats = []

    feats += one_hot(bond.GetBondType(), BOND_TYPES)
    feats.append(int(bond.GetIsConjugated()))
    feats.append(int(bond.IsInRing()))

    feats += one_hot(
        bond.GetStereo(),
        [
            Chem.rdchem.BondStereo.STEREONONE,
            Chem.rdchem.BondStereo.STEREOZ,
            Chem.rdchem.BondStereo.STEREOE,
        ],
    )

    return np.array(feats, dtype=np.float32)


def get_bond_feature_dim():
    mol = Chem.MolFromSmiles("CC")
    bond = mol.GetBondWithIdx(0)
    return len(bond_features(bond))


def smiles_to_dgl_graph(smiles):
    """
    Convert a SMILES string to a DGL molecular graph.
    Nodes are atoms.
    Edges are directed bonds, i->j and j->i.
    """
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    num_atoms = mol.GetNumAtoms()

    node_feats = []
    for atom in mol.GetAtoms():
        node_feats.append(atom_features(atom))

    node_feats = torch.tensor(np.stack(node_feats), dtype=torch.float32)

    src = []
    dst = []
    edge_feats = []

    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bf = bond_features(bond)

        src.extend([i, j])
        dst.extend([j, i])
        edge_feats.extend([bf, bf])

    if len(src) == 0:
        g = dgl.graph(([], []), num_nodes=num_atoms)
        g.edata["e"] = torch.zeros((0, get_bond_feature_dim()), dtype=torch.float32)
    else:
        g = dgl.graph((src, dst), num_nodes=num_atoms)
        g.edata["e"] = torch.tensor(np.stack(edge_feats), dtype=torch.float32)

    g.ndata["h"] = node_feats

    return g


def get_node_feature_dim():
    mol = Chem.MolFromSmiles("CC")
    atom = mol.GetAtomWithIdx(0)
    return len(atom_features(atom))