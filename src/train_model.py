import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from data_preprocessing import load_and_preprocess
from feature_extraction import get_features

os.makedirs("model", exist_ok=True)

df = load_and_preprocess()
X, vectorizer = get_features(df['clean_comment'])
y = df['CLASS']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = MultinomialNB()
model.fit(X_train, y_train)

with open("model/spam_model.pkl", "wb") as f:
    pickle.dump((model, vectorizer), f)

print("✅ Model trained and saved successfully")
