import pickle

with open("model/spam_model.pkl", "rb") as f:
    model, vectorizer = pickle.load(f)

comment = input("Enter YouTube comment: ")

comment_vec = vectorizer.transform([comment])
result = model.predict(comment_vec)

if result[0] == 1:
    print("🚨 Spam Comment")
else:
    print("✅ Genuine Comment")
