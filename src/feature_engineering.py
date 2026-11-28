
import numpy as np

from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold


# Molecular descriptors
DESCRIPTOR_FUNCTIONS = Descriptors.descList

DESCRIPTOR_NAMES = [
    name for name, function in DESCRIPTOR_FUNCTIONS
]

# Morgan fingerprint generator
MORGAN_SIZE = 2048
MORGAN_RADIUS = 2

MORGAN_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
    radius=MORGAN_RADIUS,
    fpSize=MORGAN_SIZE
)


def smiles_to_descriptors(smiles):
    """
    Convert SMILES into a combined numerical
    representation of molecular descriptors
    and Morgan fingerprints.
    """

    molecule = Chem.MolFromSmiles(smiles)

    if molecule is None:
        raise ValueError("Invalid SMILES notation.")

    # Calculate molecular descriptors
    descriptors = []

    for name, function in DESCRIPTOR_FUNCTIONS:
        try:
            value = float(function(molecule))

            if not np.isfinite(value):
                value = np.nan

        except Exception:
            value = np.nan

        descriptors.append(value)

    descriptors = np.asarray(
        descriptors,
        dtype=float
    )

    # Generate Morgan fingerprints
    fingerprint = MORGAN_GENERATOR.GetFingerprint(
        molecule
    )

    fingerprint_array = np.zeros(
        MORGAN_SIZE,
        dtype=np.int8
    )

    DataStructs.ConvertToNumpyArray(
        fingerprint,
        fingerprint_array
    )

    # Combine both feature types
    combined_features = np.concatenate([
        descriptors,
        fingerprint_array.astype(float)
    ])

    return combined_features


def get_descriptor_names():
    return DESCRIPTOR_NAMES


def get_feature_names():

    fingerprint_names = [
        f"Morgan_bit_{i}"
        for i in range(MORGAN_SIZE)
    ]

    return DESCRIPTOR_NAMES + fingerprint_names


def get_molecular_scaffold(smiles):
    """
    Generate the Bemis-Murcko scaffold
    for scaffold-based dataset splitting.
    """

    molecule = Chem.MolFromSmiles(smiles)

    if molecule is None:
        raise ValueError("Invalid SMILES notation.")

    scaffold = MurckoScaffold.MurckoScaffoldSmiles(
        mol=molecule
    )

    # Group acyclic molecules separately by structure
    if not scaffold:
        return "ACYCLIC_" + Chem.MolToSmiles(molecule)

    return scaffold

def get_descriptor_names():
    """
    Return names of RDKit molecular descriptors.
    Excludes Morgan fingerprint bits.
    """
    return DESCRIPTOR_NAMES
