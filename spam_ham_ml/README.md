# Spam and Ham Message Classification using Naive Bayes

## 📌 Project Overview

This project implements a **Spam vs Ham (Not Spam) text classification system** using the **Multinomial Naive Bayes algorithm**. It classifies short text messages (SMS-like data) as either *Spam* or *Ham* based on word frequency features extracted using **CountVectorizer**.

The project also evaluates the model using **5-Fold Cross-Validation** and allows **interactive testing** where users can input their own messages and view prediction confidence.

---

## 🧠 Algorithm Used

* **Feature Extraction**: Bag-of-Words using `CountVectorizer`
* **Classifier**: Multinomial Naive Bayes
* **Evaluation Method**: 5-Fold Cross-Validation

Naive Bayes is a probabilistic classifier that works well for text classification tasks by assuming independence between words.

---

## 📂 Dataset Description

* Total Messages: **40**
* Spam Messages: **20**
* Ham Messages: **20**

### Spam Examples

* "Win a free mobile now"
* "Claim your cash prize"
* "Congratulations, free voucher"

### Ham Examples

* "Meeting at 10 AM"
* "Project discussion tomorrow"
* "Doctor appointment at 5 PM"

Labels used:

* `Spam` → Unwanted promotional messages
* `Ham` → Legitimate personal or work messages

---

## ⚙️ Program Workflow

1. Define the dataset (texts and labels)
2. Convert text data into numerical features using CountVectorizer
3. Train and evaluate the model using 5-fold cross-validation
4. Train the final model on the full dataset
5. Perform interactive testing with prediction confidence

---

## ▶️ How to Run the Program

### 1️⃣ Install Required Libraries

Make sure Python is installed, then install dependencies:

```bash
pip install scikit-learn
```

### 2️⃣ Run the Script

```bash
python spam_ham_naive_bayes.py
```

---

## 🧪 Sample Interactive Usage

```
Enter a message: Win a free iPhone today
Prediction: Spam
Confidence -> Spam: 0.91, Ham: 0.09
```

```
Enter a message: Team meeting tomorrow at 10
Prediction: Ham
Confidence -> Spam: 0.12, Ham: 0.88
```

Type `exit` to stop testing.

---

## 📊 Model Evaluation

The model uses **5-Fold Cross-Validation** to estimate performance.

Output includes:

* Accuracy for each fold
* Average accuracy across all folds

This helps ensure the model generalizes well despite the small dataset.

---

## ⚠️ Limitations

* Uses a small dataset (only 40 messages)
* Does not understand context or sentence meaning
* Predictions depend heavily on word frequency

Words like *"free"* or *"congratulations"* may bias predictions toward spam.

---

## 🔍 Learning Outcomes

* Understanding of text preprocessing using Bag-of-Words
* Hands-on experience with Naive Bayes classification
* Interpretation of probability-based predictions
* Comparison foundation for advanced models like BERT

---

## 📌 Future Enhancements

* Increase dataset size
* Add TF-IDF features
* Compare with Logistic Regression or SVM
* Implement Deep Learning models (e.g., DistilBERT)

---

