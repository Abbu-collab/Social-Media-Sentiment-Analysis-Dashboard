import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from src.preprocess import load_and_clean

def train_model():
    df = load_and_clean()

    X = df['clean_text']
    y = df['sentiment']

    vectorizer = TfidfVectorizer()
    X_vec = vectorizer.fit_transform(X)

    model = LogisticRegression()
    model.fit(X_vec, y)

    predictions = model.predict(X_vec)

    # Accuracy
    acc = accuracy_score(y, predictions)
    print("Accuracy:", acc)

    # Create outputs folder if not exists
    os.makedirs("outputs", exist_ok=True)

    # Confusion Matrix
    cm = confusion_matrix(y, predictions)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title("Confusion Matrix")
    plt.savefig("outputs/confusion_matrix.png")
    plt.clf()

    # Classification Report
    report = classification_report(y, predictions)
    with open("outputs/report.txt", "w") as f:
        f.write(report)

    print("\nClassification Report:\n", report)

    # Save model
    os.makedirs("models", exist_ok=True)
    pickle.dump(model, open('models/model.pkl', 'wb'))
    pickle.dump(vectorizer, open('models/vectorizer.pkl', 'wb'))

    print("\nModel saved successfully!")