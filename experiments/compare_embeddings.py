"""Would a small language model do better than word counts?

Uses all-MiniLM-L6-v2 to turn each review into 384 numbers, then the same
classifier and the same five folds of the training part as train.py. Takes a few
minutes on a four-core CPU. Needs: pip install onnxruntime "tokenizers==0.22.1"

Download and unpack the model first, then pass its folder:
https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz
python -m experiments.compare_embeddings path/to/onnx
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

from reviews.data import SEED, load_reviews, split_by_product
from reviews.model import build_model

OUT = Path(__file__).resolve().parent.parent / "results" / "embeddings.json"


def embed(texts, folder, batch=64):
    import onnxruntime
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))
    tokenizer.enable_truncation(192)
    tokenizer.enable_padding()
    session = onnxruntime.InferenceSession(
        str(Path(folder) / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    order = np.argsort([len(text) for text in texts])
    vectors = np.zeros((len(texts), 384), dtype="float32")
    for start in range(0, len(texts), batch):
        rows = order[start : start + batch]
        encoded = tokenizer.encode_batch([texts[row] for row in rows])
        ids = np.array([item.ids for item in encoded])
        mask = np.array([item.attention_mask for item in encoded])
        output = session.run(
            None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        )[0]
        mean = (output * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        vectors[rows] = mean / np.linalg.norm(mean, axis=1, keepdims=True)
    return vectors


def compare(train, vectors):
    truth = train["negative"].astype(int).to_numpy()
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {"Word counts": [], "MiniLM": [], "Average of both": []}
    for fit, held_out in folds.split(train, truth, groups=train["product"]):
        words = build_model().fit(train["text"].iloc[fit], truth[fit])
        meaning = LogisticRegression(alpha=0.1, class_weight="balanced", max_iter=2000)
        meaning.fit(vectors[fit], truth[fit])
        a = words.predict_proba(train["text"].iloc[held_out])[:, 1]
        b = meaning.predict_proba(vectors[held_out])[:, 1]
        for name, score in (("Word counts", a), ("MiniLM", b), ("Average of both", (a + b) / 2)):
            results[name].append(average_precision_score(truth[held_out], score))
    return {name: {"mean": float(np.mean(v)), "folds": v} for name, v in results.items()}


if __name__ == "__main__":
    reviews = split_by_product(load_reviews())
    train = reviews[(reviews["part"] == "train") & reviews["negative"].notna()]
    results = compare(train, embed(train["text"].tolist(), sys.argv[1]))
    OUT.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
