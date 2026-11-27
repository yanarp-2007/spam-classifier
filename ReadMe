# Spam Message Classifier

A text classifier that labels SMS messages as spam or ham (not spam), built with TF-IDF features and a Multinomial Naive Bayes model.

## Dataset
[UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection): 5,572 messages, about 87% ham and 13% spam.
The dataset is not included in this repo. Download it from the link above and place the file `SMSSpamCollection` in the project folder.

## Method
1. Load the data with pandas (tab-separated, no header row)
2. Split 80/20 into training and test sets (`random_state=42`)
3. Convert text to numbers with TF-IDF (English stop words removed)
4. Train a Multinomial Naive Bayes classifier
5. Evaluate on the held-out test set and save the model with joblib

## Results
Evaluated on 1,115 unseen test messages:

| Metric | Value |
|---|---|
| Accuracy | 97.8% |
| Spam precision | 1.00 |
| Spam recall | 0.84 |
| Spam F1-score | 0.91 |

The dataset is imbalanced (always predicting "ham" would score about 87%), so precision and recall for the spam class are reported alongside accuracy.

## How to run
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python train.py      # trains the model, prints metrics, saves model.pkl and vectorizer.pkl
python predict.py    # type your own messages to classify them
```

## Example
![Example output](images/example.png)

## Limitations
- The dataset is old UK/Singapore SMS spam, so the model misses modern phishing-style messages (for example, KYC or account-suspension scams).
- It can flag normal messages that use words common in spam, such as "urgent" or "call".
- About 16% of spam in the test set was missed (recall 0.84).
- Trained on SMS, so it is not suitable for classifying full emails.

## Future work
- Train on newer, India-specific spam data
- Tune the decision threshold to balance precision and recall
- Compare with Logistic Regression and other models
- Serve the model as an API with FastAPI

## Tech stack
Python, pandas, scikit-learn, joblib