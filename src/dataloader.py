import pandas as pd
DATA_PATH = "data/spam.csv"
def load_data(path=DATA_PATH):
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label", "message"]
    )
    return df


# if __name__ == "__main__":
#     df = load_data()
#     print("Dataset shape:", df.shape)
#     print("\nFirst 5 records:")
#     print(df.head())
#     print("\nClass distribution:")
#     print(df["label"].value_counts())