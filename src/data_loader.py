import os
import pandas as pd
from urllib.request import urlretrieve

DATA_URL = (
    "https://deepchemdata.s3-us-west-1.amazonaws.com/"
    "datasets/delaney-processed.csv"
)

DATA_PATH = os.path.join(
    "data",
    "delaney-processed.csv"
)


def load_dataset():

    os.makedirs("data", exist_ok=True)

    if not os.path.exists(DATA_PATH):

        print("Downloading ESOL dataset...")

        urlretrieve(DATA_URL, DATA_PATH)

    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    return df


if __name__ == "__main__":

    dataset = load_dataset()

    print(dataset.head())

    print("\nDataset columns:")
    print(dataset.columns.tolist())