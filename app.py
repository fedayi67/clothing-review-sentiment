"""Streamlit app: try a review, see the complaints, find products to check."""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from reviews.model import explain
from reviews.topics import find_topics

HERE = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
    saved = joblib.load(HERE / "models" / "sentiment.joblib")
    return saved["model"], saved["cutoff"]


@st.cache_data
def load_results():
    results = HERE / "results"
    return (
        json.loads((results / "scores.json").read_text()),
        pd.read_csv(results / "complaints.csv"),
        pd.read_csv(results / "products.csv"),
    )


st.set_page_config(page_title="Review complaint finder", layout="centered")
model, cutoff = load_model()
scores, complaints, products = load_results()

st.title("Review complaint finder")
st.write("Finds unhappy customers in clothing reviews and shows what went wrong.")
try_it, topics_tab, products_tab = st.tabs(["Try a review", "What people complain about", "Products to check"])

with try_it:
    text = st.text_area(
        "Review",
        "I wanted to love this dress, but it runs very large and the fabric is not soft at all. Returning it.",
        height=120,
    )
    if text.strip():
        chance = float(model.predict_proba([text])[0, 1])
        if chance >= cutoff:
            st.error("Flagged as negative: someone should read this one.")
        else:
            st.success("Not flagged: reads as positive.")
        st.caption(
            f"Model score {chance:.2f}, flagged from {cutoff:.2f}. "
            "The score ranks reviews; it is not an exact probability."
        )
        found = find_topics(text)
        if found:
            st.write("**Possible complaints**")
            for topic, words in found.items():
                st.write(f"- {topic}: “{words}”")
        else:
            st.write("No known complaint topic found.")
        push = explain(model, text)
        if len(push):
            st.write("**Words that mattered most** (right of zero means more negative)")
            st.bar_chart(push.sort_values(ascending=False).rename("Push towards negative"), horizontal=True, sort=False)

with topics_tab:
    st.write(
        "Size comes up most, but happy customers mention it too. "
        "Shape and quality problems are the ones that separate unhappy customers from happy ones."
    )
    shares = complaints.set_index("topic")[["negative_reviews", "positive_reviews"]] * 100
    shares.columns = ["Negative reviews (%)", "Positive reviews (%)"]
    st.bar_chart(shares, horizontal=True, sort=False, stack=False, color=["#c2410c", "#94a3b8"])
    st.caption("Share of reviews that mention each topic. One review can mention several.")

with products_tab:
    department = st.selectbox("Department", ["All", *sorted(products["department"].unique())])
    shown = products if department == "All" else products[products["department"] == department]
    st.dataframe(
        shown.assign(raw=shown["raw"] * 100, adjusted=shown["adjusted"] * 100),
        hide_index=True,
        column_config={
            "product": st.column_config.NumberColumn("Product", format="%d"),
            "department": "Department",
            "reviews": "Reviews",
            "negative": "Negative",
            "raw": st.column_config.NumberColumn("Negative share", format="%.0f%%"),
            "adjusted": st.column_config.NumberColumn("Adjusted share", format="%.0f%%"),
            "main_complaint": "Main complaint",
            "main_complaint_reviews": "Mentions",
        },
    )
    st.caption(
        "Products with at least 20 rated reviews. The adjusted share pulls products "
        "with few reviews towards the shop average."
    )
