"""Rank products by how unhappy their customers are."""

import pandas as pd

from reviews.topics import topic_table


def product_table(reviews, minimum=20):
    """Share of negative reviews per product, pulled towards the shop average.

    One bad review out of two is not proof of a bad product. 'adjusted' adds
    the shop average as if it were extra reviews, so small products need more
    evidence to reach the top. The weight comes from how much products differ.
    """
    rated = reviews[reviews["negative"].notna()]
    table = rated.groupby("product").agg(
        department=("department", "first"),
        reviews=("negative", "size"),
        negative=("negative", "sum"),
    )
    table["negative"] = table["negative"].astype(int)
    table["raw"] = table["negative"] / table["reviews"]
    average = table["negative"].sum() / table["reviews"].sum()

    big = table[table["reviews"] >= minimum]
    chance = (average * (1 - average) / big["reviews"]).mean()
    real_difference = max(big["raw"].var() - chance, 1e-6)
    weight = average * (1 - average) / real_difference - 1
    table["adjusted"] = (table["negative"] + weight * average) / (table["reviews"] + weight)

    complaints = rated[rated["negative"] == 1]
    topics = topic_table(complaints["text"]).groupby(complaints["product"]).sum()
    main = topics.idxmax(axis=1).where(topics.max(axis=1) > 0)
    table["main_complaint"] = main.reindex(table.index)
    table["main_complaint_reviews"] = topics.max(axis=1).reindex(table.index).fillna(0).astype(int)
    ranked = table[table["reviews"] >= minimum].sort_values("adjusted", ascending=False)
    return ranked.reset_index()
