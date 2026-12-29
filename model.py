import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from dataset import load_dataset

# Model save karne ka path (tumhare folder ke mutabiq 'Models' handle kiya hai)
MODEL_DIR = "Models" if os.path.exists("Models") else "models"
os.makedirs(MODEL_DIR, exist_ok=True)
MODEL_PATH = os.path.join(MODEL_DIR, "urdu_sentiment_model.pkl")

def train_and_save_model():
    print("Dataset load ho raha hai...")
    df = load_dataset()
    X = df["text"]
    y = df["sentiment"]

    # TF-IDF + Logistic Regression Pipeline
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=1000))
    ])

    print("Model train ho raha hai...")
    model.fit(X, y)

    joblib.dump(model, MODEL_PATH)
    print(f"Model kamyabi se save ho gaya: {MODEL_PATH}")
    return model

def load_model():
    if not os.path.exists(MODEL_PATH):
        return train_and_save_model()
    return joblib.load(MODEL_PATH)

def predict_sentiment(text):
    if not text or not text.strip():
        return "Baraye meherbani koi Urdu jumla likhein.", {}
    
    model = load_model()
    prediction = model.predict([text])[0]
    probabilities = model.predict_proba([text])[0]
    classes = model.classes_
    
    confidence_scores = {cls: round(float(prob), 4) for cls, prob in zip(classes, probabilities)}
    return prediction, confidence_scores

if __name__ == "__main__":
    train_and_save_model()