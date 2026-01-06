import pickle
from sklearn.metrics import accuracy_score, classification_report
from data_preprocessing import load_and_preprocess

with open("model/spam_model.pkl", "rb") as f:
    model, vectorizer = pickle.load(f)

df = load_and_preprocess()
X = vectorizer.transform(df['clean_comment'])
y = df['CLASS']

predictions = model.predict(X)

print("Accuracy:", accuracy_score(y, predictions))
print(classification_report(y, predictions))
