import sys
import joblib

from preprocess import clean_text

MODEL_PATH = "models/svm_model.pkl"
VECTORIZER_PATH = "models/tfidf_vectorizer.pkl"


def predict_sms(message):

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    cleaned_message = clean_text(message)

    message_tfidf = vectorizer.transform([cleaned_message])

    prediction = model.predict(message_tfidf)[0]

    if prediction == 1:
        return "SPAM"
    return "HAM"


if __name__ == "__main__":
    if len(sys.argv) > 1:
        message = " ".join(sys.argv[1:])
    else:
        message = input("Enter an SMS message: ")

    result = predict_sms(message)

    print(f"\nPrediction: {result}")