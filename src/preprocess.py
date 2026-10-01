import re
import string


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)         # Removal of URL
    text = re.sub(r"\S+@\S+", "", text)                     #Removal of email addresses
    text = re.sub(r"\d+", "", text)                     #Removal of numbers
    text = text.translate(str.maketrans("", "", string.punctuation))    #Removal of punctuations
    text = re.sub(r"\s+", " ", text).strip()            #Extra white space
    return text


def preprocess_data(df):
    df = df.copy()
    df = df.dropna(subset=["message", "label"])
    df["message"] = df["message"].apply(clean_text)

    df["label"] = df["label"].map({
        "ham": 0,
        "spam": 1
    })
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    return df


# if __name__ == "__main__":
#     from dataloader import load_data

#     df = load_data()
#     df = preprocess_data(df)
#     print("Preprocessed dataset shape:", df.shape)
#     print("\nFirst 5 records:")
#     print(df.head())
#     print("\nClass distribution:")
#     print(df["label"].value_counts())