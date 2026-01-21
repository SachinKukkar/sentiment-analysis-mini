import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib
from preprocess import clean_text

df = pd.read_csv("data/sample_reviews.csv")
df["text"] = df["text"].apply(clean_text)

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", LogisticRegression(max_iter=200))
])

model.fit(df["text"], df["label"])

joblib.dump(model, "sentiment_model.pkl")
print("Model trained and saved successfully")
