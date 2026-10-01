# SMS Spam Classifier

A machine learning project that classifies SMS messages as **Spam** or **Ham** using **TF-IDF** and a **Linear Support Vector Machine (SVM)**.

## Dataset

This project uses the **SMS Spam Collection Dataset** from the UCI Machine Learning Repository.

* `ham` → Legitimate SMS
* `spam` → Spam SMS

## Technologies

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn
* Joblib

## ML Pipeline

```text
SMS Dataset
    ↓
Text Preprocessing
    ↓
Train/Test Split
    ↓
TF-IDF Vectorization
    ↓
Linear SVM
    ↓
Model Evaluation
    ↓
Spam / Ham Prediction
```

## Project Structure

```text
SMS-Spam-Classifier/
│
├── data/
│   └── spam.csv
│
├── models/
│   ├── svm_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── notebooks/
│   └── exploration.ipynb
│
├── src/
│   ├── dataloader.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── requirements.txt
└── README.md
```

## How to Run

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python src/train.py
```

### 3. Evaluate the Model

```bash
python src/evaluate.py
```

### 4. Predict an SMS

```bash
python src/predict.py
```

## Results

The model achieves approximately **98% accuracy** on the held-out test set.

## Limitations

The dataset mainly contains English SMS messages. Therefore, performance may vary on messages containing languages, vocabulary, or patterns that are not well represented in the training data.

## Learning Goals

This project demonstrates:

* Text preprocessing
* TF-IDF feature extraction
* Support Vector Machine classification
* Hyperparameter experimentation
* Model evaluation
* Understanding real-world ML limitations
