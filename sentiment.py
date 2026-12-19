"""Shared training and prediction logic. Training receives the actual upload bytes."""
from html import unescape
from io import BytesIO
import re
from time import perf_counter

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

STOP_WORDS = sorted(ENGLISH_STOP_WORDS.difference(
    {"no", "nor", "not", "never", "without", "nothing", "neither", "hardly"}
))


def clean_text(text):
    text = re.sub(r"<[^>]*>", " ", unescape(str(text))).lower().replace("’", "'")
    text = re.sub(r"\b(?:can't|cannot)\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"n't\b", " not", text)
    return " ".join(re.findall(r"[a-z]+", text))


def prepare_reviews(content):
    frame = pd.read_csv(BytesIO(content), dtype=str, keep_default_na=False)
    frame.columns = frame.columns.str.strip().str.lower()
    if not {"review", "sentiment"} <= set(frame.columns) or not frame.columns.is_unique:
        raise ValueError("Use a CSV with separate review and sentiment columns.")
    frame = frame[["review", "sentiment"]].copy()
    frame["sentiment"] = frame.sentiment.str.strip().str.lower()
    if not frame.sentiment.isin(["negative", "positive"]).all():
        raise ValueError("Every sentiment must be positive or negative.")
    frame["clean"] = frame.review.map(clean_text)
    if frame.clean.eq("").any():
        raise ValueError("Each review must contain English words.")
    if frame.groupby("clean").sentiment.nunique().gt(1).any():
        raise ValueError("Identical cleaned reviews have conflicting labels.")
    frame = frame.drop_duplicates("clean").reset_index(drop=True)
    frame["label"] = frame.sentiment.eq("positive").astype(int)
    if any((frame.label == label).sum() < 8 for label in (0, 1)):
        raise ValueError("Supply at least eight distinct reviews for each label.")
    frame["review_length"] = frame.review.str.split().str.len()
    return frame


def train_all_models(content):
    df = prepare_reviews(content)
    train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df.label)
    tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), stop_words=STOP_WORDS)
    features = tfidf.fit_transform(train.clean)
    holdout = tfidf.transform(test.clean)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "SVM": CalibratedClassifierCV(LinearSVC(max_iter=3000, random_state=42, dual=True)),
    }
    results = {}
    for name, model in models.items():
        start = perf_counter()
        model.fit(features, train.label)
        duration = perf_counter() - start
        pred = model.predict(holdout)
        results[name] = {
            "model": model, "time": duration,
            "acc": accuracy_score(test.label, pred),
            "f1": f1_score(test.label, pred, zero_division=0),
            "macro_f1": f1_score(test.label, pred, average="macro", zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(test.label, pred),
            "log_loss": log_loss(test.label, model.predict_proba(holdout), labels=[0, 1]),
            "cm": confusion_matrix(test.label, pred),
            "report": classification_report(test.label, pred, target_names=["Negative", "Positive"],
                                            output_dict=True, zero_division=0),
        }
    return tfidf, results, max(results, key=lambda name: (results[name]["balanced_accuracy"], results[name]["macro_f1"])), df


def predict_with_model(text, tfidf, model):
    vector = tfidf.transform([clean_text(text)])
    return model.predict(vector)[0], model.predict_proba(vector)[0]


def contributions(text, tfidf, logistic):
    """Signed feature contributions to log-odds, excluding the intercept."""
    row = tfidf.transform([clean_text(text)])
    names = tfidf.get_feature_names_out()
    values = row.data * logistic.coef_[0, row.indices]
    return sorted(zip(names[row.indices], values), key=lambda item: -abs(item[1]))
