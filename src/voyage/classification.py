"""
The gender-label classifier (Phase 10): features, candidates, metrics, quality gate.

What the data allows (Phase 3, confirmed here):
  * three labels, about a third each: female 448, male 452, "none" 440 (meaning not documented);
  * company and age carry no signal (chi-square p = 0.37, ANOVA p = 0.62);
  * only the FIRST NAME does, and most first names occur once, so the model learns from the
    letters of the name (character n-grams: "ine", "son", ...), not from memorised names;
  * the "none" users share first names with everyone else, so "none" can't be predicted well.

Privacy by design: the deployed model uses the first name only (no company, no age: they add nothing),
and the API never logs the names it receives.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
CLASSES = ["female", "male", "none"]
INPUTS = ["first_name", "company", "age"]


def first_name(full_name: str) -> str:
    """'Wilma Mcinnis' → 'wilma'. Lower case, letters only (accents kept), first word."""
    words = str(full_name).strip().split()
    if not words:
        return ""
    return re.sub(r"[^\w]|[\d_]", "", words[0].lower())


def prepare(rows: pd.DataFrame | list[dict]) -> pd.DataFrame:
    """The classifier's input table, from users rows (name, company, age) or API requests.
    company/age are optional (only the comparison candidates use them)."""
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    if "name" not in df.columns:
        raise ValueError("missing column: name")
    return pd.DataFrame({
        "first_name": [first_name(n) for n in df["name"].tolist()],
        "company": [str(c) for c in df["company"].tolist()] if "company" in df.columns else ["?"] * len(df),
        "age": [float(a) for a in df["age"].tolist()] if "age" in df.columns else [42.0] * len(df),
    })


# ---------------------------------------------------------------------------- candidates
@dataclass
class Candidate:
    name: str
    kind: str              # "baseline" or "model"
    params: dict
    make: Callable[[], Pipeline]
    explain: str


def _name_tfidf(lo: int, hi: int):
    # char_wb = character pieces inside word boundaries: " wi", "wil", "ilm", "lma", "ma "
    return ("name", TfidfVectorizer(analyzer="char_wb", ngram_range=(lo, hi)), "first_name")


def candidates() -> list[Candidate]:
    return [
        Candidate("majority", "baseline", {"strategy": "most_frequent"},
                  lambda: Pipeline([("model", DummyClassifier(strategy="most_frequent"))]),
                  "Always answer the most common label"),
        Candidate("random_by_share", "baseline", {"strategy": "stratified"},
                  lambda: Pipeline([("model", DummyClassifier(strategy="stratified", random_state=SEED))]),
                  "Guess at random, in the same proportions as the data"),
        Candidate("company_age_logistic", "model", {"inputs": "company (one-hot), age (scaled)"},
                  lambda: Pipeline([("prep", ColumnTransformer([
                      ("company", OneHotEncoder(handle_unknown="ignore"), ["company"]),
                      ("age", StandardScaler(), ["age"])])),
                      ("model", LogisticRegression(max_iter=2000))]),
                  "Company and age only: should be no better than guessing"),
        Candidate("name_naive_bayes", "model", {"inputs": "first-name letters 1-3", "alpha": 1.0},
                  lambda: Pipeline([("prep", ColumnTransformer([
                      ("name", CountVectorizer(analyzer="char_wb", ngram_range=(1, 3)), "first_name")])),
                      ("model", MultinomialNB(alpha=1.0))]),
                  "Counts of letter pieces in the first name, naive Bayes"),
        Candidate("name_logistic", "model", {"inputs": "first-name letters 2-4", "C": 1.0},
                  lambda: Pipeline([("prep", ColumnTransformer([_name_tfidf(2, 4)])),
                                    ("model", LogisticRegression(max_iter=2000, C=1.0))]),
                  "Letter pieces of the first name (TF-IDF), logistic regression"),
        Candidate("name_logistic_wide", "model", {"inputs": "first-name letters 2-5", "C": 10.0},
                  lambda: Pipeline([("prep", ColumnTransformer([_name_tfidf(2, 5)])),
                                    ("model", LogisticRegression(max_iter=3000, C=10.0))]),
                  "Longer letter pieces, weaker regularisation"),
        Candidate("name_company_age_logistic", "model",
                  {"inputs": "first-name letters 2-4 + company + age", "C": 1.0},
                  lambda: Pipeline([("prep", ColumnTransformer([
                      _name_tfidf(2, 4),
                      ("company", OneHotEncoder(handle_unknown="ignore"), ["company"]),
                      ("age", StandardScaler(), ["age"])])),
                      ("model", LogisticRegression(max_iter=2000, C=1.0))]),
                  "Name letters plus company and age: do they add anything?"),
    ]


# ---------------------------------------------------------------------------- evaluation
def metrics(y_true, y_pred) -> dict:
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=CLASSES, zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred))}


def per_class(y_true, y_pred) -> dict:
    from sklearn.metrics import precision_recall_fscore_support
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    return {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i, c in enumerate(CLASSES)}


def confusion(y_true, y_pred) -> list[list[int]]:
    return confusion_matrix(y_true, y_pred, labels=CLASSES).tolist()


def split(users: pd.DataFrame, test_size=0.2, seed=SEED):
    """Stratified: each label keeps its share in train and test."""
    return train_test_split(users, test_size=test_size, stratify=users["gender"].astype(str), random_state=seed)


def cross_validate(cand: Candidate, X: pd.DataFrame, y: np.ndarray, repeats=3) -> dict:
    """Repeated stratified 5-fold (names may repeat across folds: realistic for known names)."""
    scores = []
    for rep in range(repeats):
        pred = np.empty(len(y), dtype=object)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(X, y):
            pred[te] = cand.make().fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        scores.append(metrics(y, pred))
    return {k: float(np.mean([s[k] for s in scores])) for k in scores[0]}


def cross_validate_unseen_names(cand: Candidate, X: pd.DataFrame, y: np.ndarray) -> dict:
    """Stress test: every first name in a test fold is absent from its training folds."""
    pred = np.empty(len(y), dtype=object)
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    for tr, te in cv.split(X, y, groups=X["first_name"]):
        pred[te] = cand.make().fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    return metrics(y, pred)


def coverage_curve(proba: np.ndarray, y_true, classes, thresholds=None) -> pd.DataFrame:
    """If the model only answers when its top probability ≥ t: how many users get an answer,
    and how often is that answer right?"""
    thresholds = thresholds if thresholds is not None else np.round(np.arange(0.34, 0.91, 0.02), 2)
    top = proba.max(axis=1)
    pred = np.asarray(classes)[proba.argmax(axis=1)]
    y_true = np.asarray(y_true)
    rows = []
    for t in thresholds:
        m = top >= t
        rows.append({"threshold": float(t), "coverage": float(m.mean()),
                     "accuracy": float((pred[m] == y_true[m]).mean()) if m.any() else np.nan})
    return pd.DataFrame(rows)


def quality_gate(test_macro_f1: float, best_baseline_macro_f1: float, champion_macro_f1: float | None,
                 min_gain=0.10, max_loss=0.02) -> tuple[bool, list[str]]:
    """Promote only if macro F1 beats the best baseline by ≥ 0.10 (absolute) and is no more
    than 0.02 below the current champion."""
    reasons = []
    ok1 = test_macro_f1 >= best_baseline_macro_f1 + min_gain
    reasons.append(f"{'PASS' if ok1 else 'FAIL'}: macro F1 {test_macro_f1:.3f} vs best baseline "
                   f"{best_baseline_macro_f1:.3f} (must be ≥ {best_baseline_macro_f1 + min_gain:.3f})")
    ok2 = True
    if champion_macro_f1 is None:
        reasons.append("PASS: no champion yet")
    else:
        ok2 = test_macro_f1 >= champion_macro_f1 - max_loss
        reasons.append(f"{'PASS' if ok2 else 'FAIL'}: macro F1 {test_macro_f1:.3f} vs champion "
                       f"{champion_macro_f1:.3f} (must be ≥ {champion_macro_f1 - max_loss:.3f})")
    return ok1 and ok2, reasons
