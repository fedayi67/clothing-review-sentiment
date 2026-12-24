# Review complaint finder

Most online reviews are happy, so the unhappy ones are easy to miss. This project finds them in clothing reviews and shows what went wrong.

I worked on review sentiment in a team project for an e-commerce company. **This is new code on public data.** It contains no company reviews, code or results.

## Results

On 3,963 test reviews of products the model had never seen, 12% of them negative:

| | Negative reviews found | Flags that were right | Accuracy |
|---|---|---|---|
| **This model** | **87%** | **73%** | **94.5%** |
| Always say "positive" | 0% | - | 88.0% |
| VADER, standard cut-off | 26% | 69% | 89.7% |
| VADER, cut-off tuned like this model's | 85% | 26% | 69.3% |
| Model trained on VADER's labels | 32% | 82% | 91.0% |

[VADER](https://github.com/cjhutto/vaderSentiment) is a ready-made sentiment tool that scores text with a word list. The 95% range for this model is 83% to 89% of negative reviews found and 69% to 76% of flags right.

In practice, a person reads 567 flagged reviews instead of all 3,963, and sees 412 of the 475 negative ones.

**What I take from this**

- **Accuracy hides the problem.** Always saying "positive" scores 88% and finds nobody who is unhappy.
- **Labels matter more than the model.** The same kind of model finds 32% of negative reviews when it learns from VADER's opinion, and 87% when it learns from customers' stars and gets a tuned cut-off.
- **Small words matter.** Many cleaning steps delete "not". Here "flattering" pushes towards positive and "not flattering" pushes harder towards negative. Keeping such words raised average precision from 0.83 to 0.86.

## What customers complain about

| Topic | In negative reviews | In positive reviews | Times more |
|---|---|---|---|
| Size and length | 41% | 25% | 1.6 |
| Shape and look | 37% | 9% | 4.3 |
| Fabric and comfort | 24% | 12% | 2.1 |
| Quality and wear | 22% | 6% | 4.0 |
| Not like the picture | 13% | 5% | 2.4 |
| Price | 9% | 5% | 1.9 |

Size comes up most, but happy customers mention it too, often as advice. **An unflattering shape or poor quality is what sets unhappy customers apart.** The app also ranks products by their share of negative reviews and shows the main complaint for each.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
streamlit run app.py       # try a review, see complaints and products
python train.py            # optional: trains again, about 1 minute
```

Use Python 3.12 or newer. The trained model is included.

## How it works

1. **Labels:** 1 or 2 stars is negative, 4 or 5 is positive. Three stars is mixed, so it is left out of training and scoring.
2. **Split by product:** 60% for training, 20% for choosing the cut-off, 20% for the test. All reviews of a product stay together.
3. **Model:** counts of words and word pairs (TF-IDF), then logistic regression.
4. **Cut-off:** the strictest one that still finds 85% of negative reviews in the second part. The target was set before looking at the test.
5. **Topics:** readable word patterns such as "runs large" or "fell apart", written from training reviews.

I also tried a small language model (all-MiniLM-L6-v2, used as it comes). In five-fold tests on the training part its average precision was 0.78, against 0.86 for word counts and 0.88 for both together. I kept word counts, because they are smaller, faster and easy to explain. See `experiments/`.

## Limits

- **Three-star reviews are not in the scores.** The model flags 59% of them, so a real shop would read more reviews than the table suggests.
- **Topics are approximate.** On 100 labelled negative test reviews, the patterns found 62% to 88% of the complaints for five topics, but only 32% for "not like the picture", so that one is undercounted. The labels have not been independently checked.
- One shop, women's clothing, in English. The model would need new training for other products.
- The reviews have no dates, so I could not test on later reviews.
- Many long reviews are cut off at about 500 characters in the data.

## Data

[Women's E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews), 23,486 real, anonymised reviews; 22,639 are left after removing rows without text and repeats. Published as CC0 (public domain).
