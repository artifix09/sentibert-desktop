# Assignment 03 — Short Report
## BERT Training on Twitter Sentiment Dataset with PyQt GUI

**Course:** Natural Language Processing Lab
**Topic:** Twitter sentiment analysis using a trained BERT model with a PyQt desktop GUI

---

## 1. System overview

The system fine-tunes **`bert-base-uncased`** (Hugging Face Transformers,
PyTorch backend) on the **TweetEval sentiment dataset**
(https://huggingface.co/datasets/cardiffnlp/tweet_eval, SemEval-2017 Task 4),
which contains real tweets labelled **negative / neutral / positive**.
After training, the model and tokenizer are saved with `save_pretrained()` to
`saved_bert_model/` and loaded by a **PyQt5** desktop application
(`app.py`) with `from_pretrained()`. The GUI lets the user load the dataset
CSV, click any tweet to classify it, or type a new sentence manually.

## 2. Training configuration (exact values)

| Setting | Value |
|---|---|
| Model | `bert-base-uncased` (110M parameters) |
| Classes | negative, neutral, positive (3) |
| Train / validation / test split | 6,000 / 1,500 / 2,000 tweets (stratified subsamples of the official TweetEval splits; full CSV has 59,899 tweets) |
| Max epochs | 3, with **early stopping** (patience = 1 on validation loss) |
| Batch size | 16 |
| Learning rate | 2e-5, AdamW, linear schedule with 10% warmup |
| Max sequence length | 64 tokens |
| Hardware | CPU (no GPU available) |

Early stopping triggered after epoch 2 (validation loss rose from 0.666 to
0.682), and the best model from **epoch 1** was restored and saved.

## 3. Results

### Per-epoch history

| Epoch | Train loss | Train acc | Val loss | Val acc |
|---|---|---|---|---|
| 1 | 0.855 | 58.6% | **0.666** | **69.7%** |
| 2 | 0.554 | 76.1% | 0.682 | 69.3% |

### Test set (2,000 tweets, best model)

| Metric | Score |
|---|---|
| **Accuracy** | **68.7%** |
| Precision (macro) | 68.1% |
| Recall (macro) | 70.0% |
| F1-score (macro) | 68.7% |
| F1-score (weighted) | 68.6% |

Per-class results: negative F1 = 0.711, neutral F1 = 0.673, positive F1 = 0.677.

Confusion matrix (rows = actual, columns = predicted):

|  | negative | neutral | positive |
|---|---|---|---|
| **negative** | 500 | 120 | 27 |
| **neutral** | 246 | 602 | 118 |
| **positive** | 13 | 102 | 272 |

### Graphs (in `graphs/`)

- `loss_curve.png` — training vs validation loss
- `accuracy_curve.png` — training vs validation accuracy
- `confusion_matrix.png` — confusion matrix for the three sentiment classes
- `class_distribution.png` — class distribution of the dataset
- `prediction_confidence.png` — prediction confidence for sample sentences

## 4. Discussion

For reference, the published BERT baseline on this benchmark is roughly 70%
accuracy, so 68.7% from a 6,000-tweet subsample trained on CPU is a reasonable
result. The confusion matrix shows the errors are almost entirely between
*adjacent* classes: neutral tweets are misread as negative (246) or positive
(118), while direct negative↔positive confusions are rare (27 + 13). This is
expected — the boundary between "neutral" and a mildly opinionated tweet is
genuinely ambiguous even for humans. Training accuracy kept climbing (58.6% →
76.1%) while validation accuracy plateaued, a classic overfitting signal that
the early stopping mechanism correctly caught.

## 5. Paul's Critical Thinking Standards

| Standard | Application in this assignment |
|---|---|
| **Clarity** | The dataset has two working columns: `text` (the tweet) and `sentiment`/`label` (negative=0, neutral=1, positive=2). GUI workflow: Load Model → Load Dataset → click a tweet (or type one) → the predicted class and per-class confidence bars appear in the prediction panel. |
| **Accuracy** | All metrics above are reported exactly as produced by scikit-learn on the held-out test split (saved in `graphs/training_results.json`); nothing is rounded up or hidden. 68.7% is honestly below the ~70% published baseline because we trained on a CPU-feasible subsample. |
| **Precision** | Exact configuration reported: `bert-base-uncased`, 6,000/1,500/2,000 split, batch size 16, lr 2e-5, max length 64, early stopping patience 1, best epoch = 1. |
| **Relevance** | Every graph supports a claim in this report: the loss/accuracy curves show the overfitting that justified early stopping; the confusion matrix supports the adjacent-class error analysis; the class distribution supports the imbalance discussion below. |
| **Depth** | The model performs well on clearly polarized tweets (e.g. 95% confidence on "I love this new phone") but struggles on neutral ones — sports scores and news headlines with emotive words ("crashed", "disappointed") get pulled toward negative. Sarcasm and slang are also systematic failure modes since BERT's pre-training is not Twitter-specific. |
| **Logic** | The pipeline connects end-to-end: `train_bert.py` trains and saves via `save_pretrained()`; `app.py` loads the same folder via `from_pretrained()`; the GUI sends the clicked/typed text through the same tokenizer used in training, so predictions are consistent with the evaluation. |
| **Fairness** | The dataset is imbalanced (neutral ≈ 45%, negative smallest class), which biases the model toward neutral; stratified sampling and macro-averaged metrics mitigate the reporting bias. Tweets contain slang, hashtags, and `@user` masking that BERT was not pre-trained on, and the dataset's 2013–2017 origin means newer slang is unseen — predictions on current tweets may be less reliable. |

## 6. How to reproduce

```
pip install -r requirements.txt
python train_bert.py     # trains, evaluates, saves model + graphs
python app.py            # launches the PyQt GUI
```

Screenshots of the GUI (home view, dataset click prediction, manual input
prediction) are in `screenshots/`.
