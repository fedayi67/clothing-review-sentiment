import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from reviews.data import label_from_stars, load_reviews, split_by_product
from reviews.model import build_model, choose_cutoff, scores, uncertainty
from reviews.products import product_table
from reviews.topics import find_topics

HERE = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def reviews():
    return split_by_product(load_reviews())


def test_labels_come_from_stars():
    labels = label_from_stars(pd.Series([1, 2, 3, 4, 5]))
    assert labels.tolist() == [1, 1, pd.NA, 0, 0]


def test_no_product_is_in_two_parts(reviews):
    assert (reviews.groupby("product")["part"].nunique() == 1).all()


def test_parts_have_a_similar_share_of_negative_reviews(reviews):
    share = reviews.groupby("part")["negative"].mean()
    assert share.max() - share.min() < 0.02


def test_model_keeps_not():
    texts = ["it is not good", "it is good", "not soft", "so soft"] * 5
    model = build_model().fit(texts, [1, 0, 1, 0] * 5)
    assert "not good" in model[0].get_feature_names_out()
    assert model.predict(["not good", "good"]).tolist() == [1, 0]


def test_word_list_comes_from_training_reviews_only():
    model = build_model().fit(["nice dress", "bad dress"] * 5, [0, 1] * 5)
    model.predict(["zipper zipper zipper"])
    assert "zipper" not in model[0].get_feature_names_out()


def test_cutoff_reaches_the_target():
    truth = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    score = np.array([0.9, 0.8, 0.4, 0.2, 0.7, 0.3, 0.1, 0.05])
    cutoff = choose_cutoff(truth, score, 0.75)
    assert cutoff == pytest.approx(0.4)
    assert scores(truth, score >= cutoff)["negative_found"] == 0.75


def test_always_positive_finds_nothing():
    result = scores([1, 0, 0, 0], [0, 0, 0, 0])
    assert result["accuracy"] == 0.75
    assert result["negative_found"] == 0
    assert result["flags_correct"] is None


def test_scores_are_not_swapped():
    # 1 of 2 negatives found, and 1 of 3 flags correct.
    result = scores([1, 1, 0, 0, 0], [1, 0, 1, 1, 0])
    assert result["negative_found"] == pytest.approx(1 / 2)
    assert result["flags_correct"] == pytest.approx(1 / 3)


def test_uncertainty_contains_the_score():
    rng = np.random.default_rng(1)
    truth = rng.random(2000) < 0.2
    flagged = np.where(rng.random(2000) < 0.9, truth, ~truth)
    low, high = uncertainty(truth, flagged, np.arange(2000) // 10)["negative_found"]
    assert low < scores(truth, flagged)["negative_found"] < high


@pytest.mark.parametrize(
    "text, topic",
    [
        ("This runs very large.", "Size and length"),
        ("It looked like a maternity top.", "Shape and look"),
        ("The fabric is itchy.", "Fabric and comfort"),
        ("It fell apart after one wash.", "Quality and wear"),
        ("Nothing like the picture.", "Not like the picture"),
        ("Not worth the money.", "Price"),
    ],
)
def test_topics(text, topic):
    assert topic in find_topics(text)


def test_praise_is_not_a_complaint():
    assert find_topics("Perfect size, soft fabric and great quality. I love it!") == {}


def test_small_products_are_pulled_towards_the_average():
    rows = [("small", 1)] * 10 + [("small", 0)] * 10
    for number in range(20):
        rows += [(f"p{number}", 1)] * (number % 5) + [(f"p{number}", 0)] * (100 - number % 5)
    data = pd.DataFrame(rows, columns=["product", "negative"]).assign(text="runs large", department="Tops")
    row = product_table(data).set_index("product").loc["small"]
    assert data["negative"].mean() < row["adjusted"] < row["raw"] == 0.5


def test_saved_model_gives_the_published_result(reviews):
    saved = joblib.load(HERE / "models" / "sentiment.joblib")
    published = json.loads((HERE / "results" / "scores.json").read_text())["test"]["This model"]
    test = reviews[(reviews["part"] == "test") & reviews["negative"].notna()]
    flagged = saved["model"].predict_proba(test["text"])[:, 1] >= saved["cutoff"]
    result = scores(test["negative"].astype(int), flagged)
    assert result["negative_found"] == pytest.approx(published["negative_found"])
    assert result["flags_correct"] == pytest.approx(published["flags_correct"])


def test_app_runs():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(HERE / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert "Flagged as negative" in app.error[0].value
    app.text_area[0].set_value("Love it! Perfect fit and so comfortable.").run()
    assert not app.exception
    assert "Not flagged" in app.success[0].value
