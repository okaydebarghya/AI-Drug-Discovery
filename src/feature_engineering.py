import numpy as np

from rdkit import Chem
from rdkit.Chem import Descriptors


# Get all available RDKit molecular descriptors
DESCRIPTOR_FUNCTIONS = Descriptors.descList

DESCRIPTOR_NAMES = [
    name for name, function in DESCRIPTOR_FUNCTIONS
]


def smiles_to_descriptors(smiles):

    """
    Converts SMILES notation into
    numerical molecular descriptors.
    """

    molecule = Chem.MolFromSmiles(smiles)

    if molecule is None:
        raise ValueError("Invalid SMILES notation!")

    features = []

    for name, function in DESCRIPTOR_FUNCTIONS:

        try:

            value = function(molecule)

            if not np.isfinite(value):
                value = np.nan

        except Exception:

            value = np.nan

        features.append(value)

    return np.array(features, dtype=float)


def get_feature_names():

    return DESCRIPTOR_NAMES