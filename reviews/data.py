"""Load the reviews, label them from star ratings and split them by product."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

DATA = Path(__file__).resolve().parent.parent / "data" / "reviews.csv.gz"
SEED = 42

COLUMNS = {
    "Clothing ID": "product",
    "Title": "title",
    "Review Text": "body",
    "Rating": "stars",
    "Department Name": "department",
}


def label_from_stars(stars):
    """1-2 stars is negative (1), 4-5 is positive (0), 3 is mixed (missing)."""
    return stars.map({1: 1, 2: 1, 4: 0, 5: 0}).astype("Int64")


def load_reviews(path=DATA):
    raw = pd.read_csv(path)
    reviews = raw[list(COLUMNS)].rename(columns=COLUMNS)
    reviews = reviews.dropna(subset=["body"])
    reviews = reviews.drop_duplicates(subset=["product", "body"])
    reviews["title"] = reviews["title"].fillna("")
    reviews["department"] = reviews["department"].fillna("Unknown")
    reviews["text"] = (reviews["title"] + ". " + reviews["body"]).str.removeprefix(". ")
    reviews["negative"] = label_from_stars(reviews["stars"])
    return reviews.reset_index(drop=True)


def split_by_product(reviews, seed=SEED):
    """Add a 'part' column: 60% train, 20% validation, 20% test.

    All reviews of one product go to the same part, so the test measures
    products the model has never seen.
    """
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    fold = pd.Series(0, index=reviews.index)
    for number, (_, held_out) in enumerate(
        folds.split(reviews, reviews["stars"], groups=reviews["product"])
    ):
        fold.iloc[held_out] = number
    part = fold.map({0: "test", 1: "validation"}).fillna("train")
    return reviews.assign(part=part)
