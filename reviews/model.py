"""The review model, the baselines it has to beat and the way it is scored."""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

VADER_NEGATIVE = -0.05  # the cut-off VADER's authors suggest


def build_model(drop_common_words=False, pairs=True):
    """Word counts (TF-IDF) followed by logistic regression.

    The vectorizer is inside the pipeline, so its word list only ever comes
    from the reviews the model is trained on. Nothing is removed from the text:
    scikit-learn's list of common words contains "not", "no" and "never".
    """
    words = TfidfVectorizer(
        ngram_range=(1, 2) if pairs else (1, 1),
        min_df=3,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w[\w']*\b",
        stop_words=sorted(ENGLISH_STOP_WORDS) if drop_common_words else None,
    )
    # Negative reviews are rare, so each one gets more weight.
    classifier = LogisticRegression(alpha=0.1, class_weight="balanced", max_iter=2000)
    return make_pipeline(words, classifier)


def vader_scores(texts):
    """VADER's score from -1 (negative) to 1 (positive)."""
    analyzer = SentimentIntensityAnalyzer()
    return np.array([analyzer.polarity_scores(text)["compound"] for text in texts])


def choose_cutoff(truth, score, recall_target):
    """Highest cut-off that still finds the target share of negative reviews."""
    _, recall, cutoffs = precision_recall_curve(truth, score)
    return float(cutoffs[recall[:-1] >= recall_target].max())


def scores(truth, flagged, score=None):
    """The numbers that matter when only 12% of reviews are negative."""
    truth, flagged = np.asarray(truth, bool), np.asarray(flagged, bool)
    caught = (truth & flagged).sum()
    result = {
        "accuracy": float((truth == flagged).mean()),
        "negative_found": float(caught / truth.sum()),
        "flags_correct": float(caught / flagged.sum()) if flagged.any() else None,
        "share_flagged": float(flagged.mean()),
    }
    if score is not None:
        result["average_precision"] = float(average_precision_score(truth, score))
    return result


def uncertainty(truth, flagged, products, rounds=1000, seed=0):
    """95% ranges, resampling whole products because their reviews are alike."""
    table = pd.DataFrame(
        {
            "product": np.asarray(products),
            "negative": np.asarray(truth, int),
            "flagged": np.asarray(flagged, int),
        }
    )
    table["caught"] = table["negative"] * table["flagged"]
    totals = table.groupby("product")[["negative", "flagged", "caught"]].sum().to_numpy()
    picks = np.random.default_rng(seed).integers(len(totals), size=(rounds, len(totals)))
    negative, flagged_total, caught = totals[picks].sum(axis=1).T
    return {
        "negative_found": np.percentile(caught / negative, [2.5, 97.5]).tolist(),
        "flags_correct": np.percentile(caught / flagged_total, [2.5, 97.5]).tolist(),
    }


def explain(model, text, top=6):
    """Words that pushed one review towards negative (+) or positive (-)."""
    vectorizer, classifier = model[0], model[-1]
    row = vectorizer.transform([text]).tocoo()
    names = vectorizer.get_feature_names_out()
    push = pd.Series(row.data * classifier.coef_[0][row.col], index=names[row.col])
    return push.reindex(push.abs().sort_values(ascending=False).index).head(top)
