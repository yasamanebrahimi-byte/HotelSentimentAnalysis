# Hotel Review Sentiment Classification

Classifies TripAdvisor hotel reviews as positive (4-5 stars) or negative
(1-2 stars). Uses a balanced sample of 6,000 reviews with a 60/20/20
training, validation, and test split.

## Models

- 10 Basic Linguistic Features
- VADER
- Doc2Vec
- 15 Basic + Doc2Vec
- BERT-Tiny
- DistilBERT

The feature-based models use logistic regression. DistilBERT uses a pretrained
hotel-review classifier with a threshold selected on the validation split.

## How to run

Place the dataset at `data/tripadvisor_hotel_reviews.csv`, then run:

```powershell
python -m pip install -r requirements.txt
python main.py --download-nltk
```

Models are saved in `models/`. Training, validation, and test accuracy,
precision, recall, and F1 are saved in `results/metrics.csv`.
Test confusion matrices and error analysis are also saved in `results/`.

To launch the prediction GUI after training:

```powershell
python src/gui.py
```
