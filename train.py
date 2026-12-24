"""Train the model, compare it with simpler answers and save everything."""

import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

from reviews.data import SEED, load_reviews, split_by_product
from reviews.model import (
    VADER_NEGATIVE,
    build_model,
    choose_cutoff,
    scores,
    uncertainty,
    vader_scores,
)
from reviews.products import product_table
from reviews.topics import TOPICS, complaint_rates, topic_table

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RECALL_TARGET = 0.85  # decided before looking at any test result


def negative_chance(model, texts):
    return model.predict_proba(texts)[:, 1]


def compare_text_choices(train):
    """Does keeping words such as 'not' help? Tested inside the training part."""
    choices = {
        "Single words, common words removed": dict(drop_common_words=True, pairs=False),
        "Single words, all kept": dict(pairs=False),
        "Words and pairs, common words removed": dict(drop_common_words=True),
        "Words and pairs, all kept": dict(),
    }
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    truth = train["negative"].astype(int)
    results = {name: [] for name in choices}
    for fit, held_out in folds.split(train, truth, groups=train["product"]):
        for name, options in choices.items():
            model = build_model(**options).fit(train["text"].iloc[fit], truth.iloc[fit])
            chance = negative_chance(model, train["text"].iloc[held_out])
            results[name].append(average_precision_score(truth.iloc[held_out], chance))
    return {name: {"mean": float(np.mean(v)), "folds": v} for name, v in results.items()}


def check_topics():
    """Compare the word patterns with 100 labelled test reviews."""
    labelled = pd.read_csv(HERE / "data" / "topic_check.csv")
    found = topic_table(labelled["text"])
    rows = {}
    for topic in TOPICS:
        truth = labelled[topic] == 1
        both = (truth & found[topic]).sum()
        rows[topic] = {
            "labelled": int(truth.sum()),
            "flags_correct": float(both / found[topic].sum()),
            "found": float(both / truth.sum()),
        }
    return rows


def main():
    reviews = split_by_product(load_reviews())
    rated = reviews[reviews["negative"].notna()]
    train, validation, test = (
        rated[rated["part"] == part] for part in ("train", "validation", "test")
    )
    truth = {name: part["negative"].astype(int) for name, part in
             (("train", train), ("validation", validation), ("test", test))}

    model = build_model().fit(train["text"], truth["train"])
    cutoff = choose_cutoff(
        truth["validation"], negative_chance(model, validation["text"]), RECALL_TARGET
    )
    chance = negative_chance(model, test["text"])
    flagged = chance >= cutoff

    vader = {name: vader_scores(part["text"]) for name, part in
             (("train", train), ("validation", validation), ("test", test))}
    vader_cutoff = choose_cutoff(truth["validation"], -vader["validation"], RECALL_TARGET)

    # The old approach: teach a model VADER's answers instead of the customers' stars.
    vader_says_negative = {name: values < 0 for name, values in vader.items()}
    copy = build_model(drop_common_words=True).fit(train["text"], vader_says_negative["train"])
    copy_flagged = copy.predict(test["text"])

    comparison = {
        "Always say positive": scores(truth["test"], np.zeros(len(test))),
        "VADER, standard cut-off": scores(truth["test"], vader["test"] <= VADER_NEGATIVE, -vader["test"]),
        "VADER, cut-off tuned": scores(truth["test"], -vader["test"] >= vader_cutoff, -vader["test"]),
        "Model trained on VADER's labels": scores(truth["test"], copy_flagged, negative_chance(copy, test["text"])),
        "This model": scores(truth["test"], flagged, chance),
    }

    mixed = reviews[(reviews["part"] == "test") & (reviews["stars"] == 3)]
    by_stars = test.assign(flagged=flagged).groupby("stars")["flagged"].mean().to_dict()
    by_stars[3] = float((negative_chance(model, mixed["text"]) >= cutoff).mean())

    summary = {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "reviews": len(reviews),
        "parts": {name: {"reviews": len(part), "negative": int(part["negative"].sum()),
                         "products": int(part["product"].nunique())}
                  for name, part in (("train", train), ("validation", validation), ("test", test))},
        "cutoff": cutoff,
        "validation": scores(truth["validation"], negative_chance(model, validation["text"]) >= cutoff),
        "test": comparison,
        "test_range_95": uncertainty(truth["test"], flagged, test["product"]),
        "old_way_accuracy_against_vader": float((copy_flagged == vader_says_negative["test"]).mean()),
        "old_way_always_positive_against_vader": float(1 - vader_says_negative["test"].mean()),
        "flagged_by_stars": {str(int(k)): float(v) for k, v in sorted(by_stars.items())},
        "text_choices": compare_text_choices(train),
        "topic_check": check_topics(),
    }

    RESULTS.mkdir(exist_ok=True)
    (HERE / "models").mkdir(exist_ok=True)
    (RESULTS / "scores.json").write_text(json.dumps(summary, indent=2) + "\n")
    complaint_rates(reviews).round(4).to_csv(RESULTS / "complaints.csv", index_label="topic")
    product_table(reviews).round(4).to_csv(RESULTS / "products.csv", index=False)
    missed = test.assign(chance=chance, flagged=flagged)
    missed = missed[(missed["negative"] == 1) & ~missed["flagged"]].sort_values("chance")
    missed[["product", "stars", "chance", "text"]].round(3).to_csv(RESULTS / "missed.csv", index=False)
    joblib.dump({"model": model, "cutoff": cutoff}, HERE / "models" / "sentiment.joblib", compress=3)

    print(pd.DataFrame(comparison).T.astype(float).round(3).to_string())


if __name__ == "__main__":
    main()
