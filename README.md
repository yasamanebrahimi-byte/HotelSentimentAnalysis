# Hotel Review Sentiment Classification

## How to run

From the project folder, install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

Place the TripAdvisor hotel reviews CSV at:

```text
data/tripadvisor_hotel_reviews.csv
```

The CSV must contain review text and star-rating columns. On the first run,
download the required NLTK data:

```powershell
python main.py --download-nltk
```

Train and evaluate the models:

```powershell
python main.py
```

The first run downloads the pretrained compact BERT encoder. It uses frozen,
mean-pooled embeddings and the same train/validation/test split and logistic
regression classifier as Doc2Vec. The six retained comparisons are a basic
linguistic baseline, VADER, Doc2Vec, frozen BERT-Tiny, a linguistic + Doc2Vec
hybrid, and a pretrained hotel-review DistilBERT classifier. Their results and
paired review examples are summarized in `results/analysis.md`.

The workflow evaluates a pretrained hotel-review DistilBERT classifier.
Its decision threshold is selected on the validation split, and its weights
come from an external Booking.com review dataset. The checkpoint downloads on
the first run; the saved model bundle stores its checkpoint and threshold for
GUI predictions.

Optional arguments can override the input file, random seed, and Doc2Vec
settings. For example:

```powershell
python main.py --data-path path\to\reviews.csv --random-state 42
```

After training, launch the prediction GUI:

```powershell
python src/gui.py
```

## Project contents

```text
data/                         Input review data
models/                       Saved trained models
results/                      Evaluation results and analysis
src/data_preparation.py       Data cleaning, labeling, tokenization, and splits
src/feature_extraction.py     Linguistic feature extraction
src/model_registry.py         Model catalog and representation dispatch
src/model_utils.py            Shared model fitting, inference, and persistence
src/train_models.py           Classifier training
src/evaluate_models.py        Metrics and error analysis
src/gui.py                    Tkinter prediction interface
src/nlp_utils.py              Shared NLP utilities
main.py                       Training and evaluation entry point
tests/                        Project tests
requirements.txt              Python dependencies
```

Add a new representation by registering a `ModelSpec` in `src/model_registry.py`.
Its `encode` function accepts reviews and returns a two-dimensional feature
matrix. Set `feature_prefix` for vectors trained with the project's linear
classifiers. For a pretrained scorer, set `select`, `score_name`, and
`classifier`; `select` fits a decision rule on validation scores. Models that
train on the review corpus can also provide `fit`, `save`, and `load` functions;
their encoder accepts `model=` and `training=` for training-set vectors.
The training workflow and GUI call the registry, so a new representation does
not need its own module.
