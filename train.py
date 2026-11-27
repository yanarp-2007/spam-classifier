import pandas as pd 

df=pd.read_csv("SMSSpamCollection",sep="\t",names=["label","text"])
#print(df.head())
#print(df["label"].value_counts())

from sklearn.model_selection import train_test_split

X_train, X_test , y_train , y_test= train_test_split(df["text"], df["label"], test_size=0.2, random_state=42)
print(f"Training set={len(X_train)} \nTest set={len(X_test)}")

from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer=TfidfVectorizer(stop_words="english")
X_train_vec=vectorizer.fit_transform(X_train)
X_test_vec=vectorizer.transform(X_test)
#print(X_train_vec.shape)
#print(X_test_vec.shape)

from sklearn.naive_bayes import MultinomialNB
model=MultinomialNB()
model.fit(X_train_vec,y_train)

from sklearn.metrics import accuracy_score, classification_report

preds = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, preds))
print(classification_report(y_test, preds))

tests = [
    "Congratulations! You won a free iPhone, click here to claim",
    "Hey, are we meeting at 5 for the project?",
    "I call you when free...",
    "I'm free today. If you are free too let's meet up!",
    "Your account has been suspended. Verify now at bit.ly/xk29",
    "You have been selected for a cash reward. Reply YES to receive",
    "Won't be late, I won the match today haha",
    "Please call me back, it's urgent",
    "Dear customer your KYC is pending, update immediately",
]
print(model.predict(vectorizer.transform(tests)))

probs = model.predict_proba(vectorizer.transform(tests))
for t, p in zip(tests, probs):
    print(f"{p[1]:.2f} spam | {t}")

import joblib
joblib.dump(model,"model.pkl")
joblib.dump(vectorizer,"vectorizer.pkl")
print("model and vectorizer saved.")