"""Reproducible cross-validation benchmark; does not require Streamlit."""
import argparse
import json
from pathlib import Path

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from sentiment import STOP_WORDS, prepare_reviews


def evaluate(payload, folds=5):
    """Fit preprocessing inside each fold, including the SVM calibration folds."""
    frame = prepare_reviews(payload)
    if not 2 <= folds <= min(10, int(frame.label.value_counts().min())):
        raise ValueError("Folds must be between 2 and 10 and not exceed the minority class size.")

    def pipeline(model):
        return make_pipeline(TfidfVectorizer(max_features=10000, ngram_range=(1, 2),
                                            stop_words=STOP_WORDS), model)

    models = {
        "Logistic Regression": pipeline(LogisticRegression(max_iter=1000, random_state=42)),
        "Naive Bayes": pipeline(MultinomialNB(alpha=0.1)),
        "SVM": CalibratedClassifierCV(
            pipeline(LinearSVC(max_iter=3000, dual=True, random_state=42)), cv=3),
    }
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    scoring = ["accuracy", "balanced_accuracy", "f1_macro", "neg_log_loss"]
    report = {}
    for name, model in models.items():
        scores = cross_validate(model, frame.clean, frame.label, cv=cv, scoring=scoring,
                                error_score="raise")
        report[name] = {
            metric.removeprefix("neg_"): {
                "mean": float((-scores["test_" + metric] if metric.startswith("neg_")
                               else scores["test_" + metric]).mean()),
                "std": float(scores["test_" + metric].std()),
            } for metric in scoring
        }
    return {"reviews": len(frame), "folds": folds, "seed": 42, "metrics": report}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("csv", type=Path)
    cli.add_argument("--folds", type=int, default=5)
    args = cli.parse_args()
    try:
        print(json.dumps(evaluate(args.csv.read_bytes(), args.folds), indent=2))
    except (ValueError, OSError) as exc:
        cli.error(str(exc))
