"""Train the classical model used by the Streamlit demo: TF-IDF (words + characters) + Logistic Regression.

It uses the split saved on Day 10 (capstone_splits.csv), the same settings as the best baseline of Day 10
(TF-IDF words 1-2 grams + characters 2-5 grams, C=1, class-weighted), and trains on the TRAIN part only.

Usage:
    python train_baseline.py          # trains, prints VALIDATION scores, saves models/tfidf_word_char_lr.joblib
    python train_baseline.py --test   # the same, and ALSO evaluates on the TEST split.
                                      # Do this once, at the very end, and do not change the model afterwards.
"""
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.pipeline import FeatureUnion, Pipeline

SPLIT_FILE = "capstone_splits.csv"      # created by the Day 10 notebook
OUT_DIR = "models"
MODEL_FILE = os.path.join(OUT_DIR, "tfidf_word_char_lr.joblib")
INFO_FILE = os.path.join(OUT_DIR, "model_info.json")
C = 1.0                                  # best value on validation in Day 10
SEED = 42


def build_pipeline():
    # only plain scikit-learn objects (no custom Python function), so that the saved file loads anywhere
    words = TfidfVectorizer(token_pattern=r"\w+|[^\w\s]", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True)
    return Pipeline([
        ("features", FeatureUnion([("words", words), ("chars", chars)])),
        ("clf", LogisticRegression(C=C, max_iter=3000, class_weight="balanced")),
    ])


def scores(y_true, y_pred, classes):
    _, _, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    out = {"accuracy": float(accuracy_score(y_true, y_pred)),
           "macro_f1": float(f1_score(y_true, y_pred, average="macro"))}
    out.update({f"f1_{c}": float(v) for c, v in zip(classes, f)})
    return out


def bootstrap_interval(y_true, y_pred, n=500):
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        vals.append(f1_score(y_true[i], y_pred[i], average="macro"))
    return np.percentile(vals, [2.5, 97.5])


def main():
    run_test = "--test" in sys.argv
    if not os.path.exists(SPLIT_FILE):
        sys.exit(f"{SPLIT_FILE} not found. Run the Day 10 notebook first and put the file next to this script.")

    data = pd.read_csv(SPLIT_FILE)
    train, val, test = (data[data["split"] == s] for s in ("train", "val", "test"))
    print(f"train {len(train)} | validation {len(val)} | test {len(test)} messages (the test split stays unused unless --test)")

    start = time.time()
    pipe = build_pipeline().fit(train["text"].astype(str), train["label"])
    print(f"trained in {time.time() - start:.0f}s")
    classes = list(pipe.classes_)

    # the vectorizers keep a (very large) list of removed rare terms; it is not needed for predictions
    for _, vec in pipe.named_steps["features"].transformer_list:
        if hasattr(vec, "stop_words_"):
            del vec.stop_words_

    val_pred = pipe.predict(val["text"].astype(str))
    val_scores = scores(val["label"], val_pred, classes)
    print("\nVALIDATION:", {k: round(v, 4) for k, v in val_scores.items()})

    info = {
        "model": "TF-IDF (words 1-2 grams + characters 2-5 grams) + Logistic Regression, class-weighted",
        "classes": classes,
        "trained_on_messages": int(len(train)),
        "validation_macro_f1": round(val_scores["macro_f1"], 4),
        "validation_accuracy": round(val_scores["accuracy"], 4),
        "test_macro_f1": None,
        "test_interval": None,
        "scikit_learn_version": sklearn.__version__,
    }

    if run_test:
        test_pred = pipe.predict(test["text"].astype(str))
        t = scores(test["label"], test_pred, classes)
        lo, hi = bootstrap_interval(test["label"].to_numpy(), test_pred)
        info["test_macro_f1"] = round(t["macro_f1"], 4)
        info["test_interval"] = [round(float(lo), 4), round(float(hi), 4)]
        print("\nTEST (used once):", {k: round(v, 4) for k, v in t.items()})
        print(f"test macro-F1 95% bootstrap interval: [{lo:.3f}, {hi:.3f}]")

    os.makedirs(OUT_DIR, exist_ok=True)
    joblib.dump(pipe, MODEL_FILE, compress=3)
    with open(INFO_FILE, "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2)
    size_mb = os.path.getsize(MODEL_FILE) / 1e6
    print(f"\nSaved {MODEL_FILE} ({size_mb:.1f} MB) and {INFO_FILE}")
    print(f"Put this line in requirements.txt:  scikit-learn=={sklearn.__version__}")


if __name__ == "__main__":
    main()
