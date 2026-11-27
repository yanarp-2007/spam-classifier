import joblib as jb 
model=jb.load("model.pkl")
vectorizer=jb.load("vectorizer.pkl")

print("Enter a message to check if spam:(or enter 'q' to exit)", end='')

while True:
    text=input("\nMessage: ").strip()
    if(text=='q'):
        print("------Model closed------")
        break
    if not text:
        continue
    features=vectorizer.transform([text])
    label=model.predict(features)[0]
    spam_prob=model.predict_proba(features)[0][1]
    print(f"Prediction: {label}  (spam probability: {spam_prob:.2f})")