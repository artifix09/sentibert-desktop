# NLP Lab — Assignment 03
## BERT Training on Twitter Sentiment Dataset with PyQt GUI

A Twitter sentiment analysis system: a BERT model (`bert-base-uncased`) is
fine-tuned on a Twitter sentiment dataset, saved locally, and connected to a
PyQt5 desktop GUI that predicts the sentiment of clicked or typed sentences.

## Dataset source

**TweetEval — sentiment subtask** (Barbieri et al., 2020), a standard Twitter
sentiment benchmark based on SemEval-2017 Task 4.

- Source: <https://huggingface.co/datasets/cardiffnlp/tweet_eval> (config: `sentiment`)
- License: publicly available for research use
- Classes: `negative`, `neutral`, `positive` (3 classes)
- Columns used: `text` (the tweet) and `sentiment` / `label` (the class)

The training script downloads it automatically and saves it as
`dataset/twitter_sentiment.csv` so the GUI can load it with the
**Load Dataset** button.

## Project structure

```
assignment_03_bert_twitter_sentiment/
|-- train_bert.py            # training + evaluation + graphs
|-- app.py                   # PyQt5 GUI application
|-- requirements.txt
|-- README.md
|-- REPORT.md                # short report with results & critical thinking
|-- dataset/
|   |-- twitter_sentiment.csv
|-- saved_bert_model/        # saved model + tokenizer (save_pretrained)
|   |-- config.json
|   |-- model.safetensors
|   |-- tokenizer files
|-- graphs/                  # required result graphs
|   |-- loss_curve.png
|   |-- accuracy_curve.png
|   |-- confusion_matrix.png
|   |-- class_distribution.png
|   |-- prediction_confidence.png
|   |-- training_results.json
|-- screenshots/
    |-- gui_home.png
    |-- prediction_result.png
```

## How to run

### 1. Install dependencies

```
pip install -r requirements.txt
```

(For CPU-only machines: `pip install torch --index-url https://download.pytorch.org/whl/cpu` first.)

### 2. Train the model

```
python train_bert.py
```

Defaults (sized for CPU training): `bert-base-uncased`, 3 epochs, batch size 16,
learning rate 2e-5, max sequence length 64, stratified subsample of
6000 train / 1500 validation / 2000 test tweets. All of these are configurable,
e.g. `python train_bert.py --epochs 4 --train-size 0` (0 = use the full split).

The script:
1. downloads the dataset and writes `dataset/twitter_sentiment.csv`
2. fine-tunes BERT for 3-class sentiment classification
3. prints accuracy, precision, recall, F1-score and the confusion matrix
4. saves the model + tokenizer to `saved_bert_model/` via `save_pretrained()`
5. saves all required graphs to `graphs/`

### 3. Run the GUI

```
python app.py
```

Then, inside the GUI:
1. **Load Model** → select the `saved_bert_model/` folder
2. **Load Dataset** → select `dataset/twitter_sentiment.csv`
3. **Click any tweet** in the table → its predicted sentiment appears in the
   prediction panel with per-class confidence bars
4. Or **type a sentence** in the manual input box and press **Predict Sentiment**

The status chips and status bar show whether the model and dataset were loaded
successfully.

## Saved model

The trained model is saved with `model.save_pretrained()` /
`tokenizer.save_pretrained()` and loaded in the GUI with
`AutoModelForSequenceClassification.from_pretrained()` /
`AutoTokenizer.from_pretrained()`. If the folder is too large for GitHub,
re-create it by running `python train_bert.py` (or add a download link here).

## Results

See `REPORT.md` for evaluation metrics, all graphs, and the critical thinking
standards discussion.
