"""Document-type router: TF-IDF (char n-grams, robust to OCR noise) + logistic regression.

Character n-grams tolerate "Inv0ice" / "P0licy" style corruption far better than word
tokens, and a linear model gives calibrated-enough probabilities to flag low-confidence
routing for a human.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline

from .config import MIN_CLASSIFIER_CONFIDENCE, MIN_READABLE_CHARS
from .generator import training_corpus
from .schemas import ClassifiedDoc, DocType


def build_pipeline() -> Pipeline:
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2,
                        lowercase=True, max_features=20000),
        # logistic loss via SGD: same model family as LogisticRegression, ~30x faster to fit
        SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=50, tol=None, random_state=0),
    )


class DocClassifier:
    def __init__(self, pipeline: Pipeline | None = None):
        self.pipeline = pipeline or build_pipeline()
        self.fitted = False

    def fit(self, texts: list[str], labels: list[str]) -> DocClassifier:
        self.pipeline.fit(texts, labels)
        self.fitted = True
        return self

    def predict(self, texts: list[str]) -> list[tuple[DocType, float]]:
        proba = self.pipeline.predict_proba(texts)
        classes = self.pipeline.classes_
        idx = np.argmax(proba, axis=1)
        return [(DocType(classes[i]), float(proba[r, i])) for r, i in enumerate(idx)]

    def classify(self, filename: str, text: str) -> ClassifiedDoc:
        doc_type, conf = self.predict([text])[0]
        if sum(ch.isalnum() for ch in text) < MIN_READABLE_CHARS:
            status = "unreadable"  # blank or near-blank page: the model would still guess a type
        elif conf < MIN_CLASSIFIER_CONFIDENCE:
            status = "unrecognised"  # e.g. a cover letter or a document from another domain
        else:
            status = "ok"
        return ClassifiedDoc(filename=filename, doc_type=doc_type, confidence=round(conf, 4),
                             text_sha256=hashlib.sha256(normalize_text(text).encode()).hexdigest(), status=status)


def normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


def cross_validated_accuracy(folds: int = 5) -> float:
    texts, labels = training_corpus()
    return float(cross_val_score(build_pipeline(), texts, labels, cv=folds).mean())


@lru_cache(maxsize=1)
def default_classifier() -> DocClassifier:
    texts, labels = training_corpus()
    return DocClassifier().fit(texts, labels)
