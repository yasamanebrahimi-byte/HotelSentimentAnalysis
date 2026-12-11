# Hotel review sentiment comparison

The same balanced 6,000-review sample was split into 3,600 training, 1,200
validation, and 1,200 held-out test reviews. The five feature-based models use
logistic regression, with regularization `C` selected by validation F1. The
pretrained DistilBERT classifier uses a validation-selected decision threshold.
All test numbers below come from [metrics.csv](metrics.csv).

| Retained model | Test accuracy | Test F1 |
| --- | ---: | ---: |
| 10 basic linguistic features + logistic regression | 0.7358 | 0.7391 |
| VADER compound score + logistic regression | 0.7975 | 0.8256 |
| Doc2Vec + logistic regression | 0.9033 | 0.9033 |
| Frozen BERT-Tiny + logistic regression | 0.8700 | 0.8691 |
| 15 linguistic features + Doc2Vec + logistic regression | 0.9117 | 0.9125 |
| Pretrained hotel-review DistilBERT | **0.9442** | **0.9437** |

## What the comparisons show

The basic linguistic baseline uses word and sentence lengths, part-of-speech
counts, spelling measures, and related text statistics. Its lower F1 shows the
limits of these surface features for this sentiment task. VADER's single
compound score is a stronger, sentiment-specific baseline. The VADER result
here uses a logistic regression classifier trained on that score; it is not
VADER's default rule-based decision threshold.

Doc2Vec uses 100-dimensional vectors trained only on the training split. The
frozen [BERT-Tiny encoder](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2)
mean-pools non-padding token states into 128-dimensional vectors and truncates
reviews at 256 tokens. Both use the same split, classifier, and validation
selection. Doc2Vec has higher test F1 in this experiment (0.9033 versus
0.8691). This comparison does not assess larger or fine-tuned BERT models.

Adding all 15 linguistic features, including VADER, to Doc2Vec raises test F1
from 0.9033 to 0.9125. This is a small gain of 0.0092 on one held-out split,
not a significance result. The hybrid is retained as one feature-engineering
ablation rather than a separate family of linguistic-only models.

The [pretrained hotel-review DistilBERT classifier](https://huggingface.co/krimits/distilbert-hotel-reviews)
was fine-tuned externally on Booking.com reviews. Its positive-minus-negative
logit margin is truncated at 256 tokens and thresholded at **4.6700**, chosen
for validation accuracy. It scores highest on this test split, but its
external hotel-review training data makes it a transfer-learning comparison,
not a controlled architecture comparison against models trained only on the
TripAdvisor training split.

## Reviews where Doc2Vec and BERT-Tiny disagree

Both examples are from the held-out test split. Predictions use logistic
regression; the paired records are in [disagreements.csv](disagreements.csv).

1. **Review 797, true label: Negative.** "items stolen room checking agon
   alexanderplatz discovered cell phone ipod stolen luggage hotel room, warned
   sure store valuables closet safe not just passports did"
   **Doc2Vec: Positive; BERT-Tiny: Negative.** The stolen belongings convey a
   negative event even though the excerpt has few conventional negative adjectives.

2. **Review 38, true label: Negative.** "dirty hotel woderful hotel good choice
   people n't need cleanliness, attractions golf casino disco restaurants,
   thing clean beach really wonderful,"
   **Doc2Vec: Negative; BERT-Tiny: Positive.** The review mixes criticism of
   cleanliness with positive descriptions of other attractions.

These examples illustrate individual errors; they do not establish a general
advantage for either representation on a type of review.
