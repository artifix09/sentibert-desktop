"""
NLP Lab - Assignment 03
BERT Training on Twitter Sentiment Dataset
=========================================
Fine-tunes bert-base-uncased on the TweetEval "sentiment" dataset
(https://huggingface.co/datasets/cardiffnlp/tweet_eval) which contains
tweets labelled as negative / neutral / positive.

Steps:
  1. Download the dataset and save it as dataset/twitter_sentiment.csv
  2. Fine-tune BERT for 3-class sentiment classification
  3. Evaluate with accuracy, precision, recall, F1-score and confusion matrix
  4. Save the trained model + tokenizer to saved_bert_model/
  5. Save all required result graphs to graphs/

Run:
  python train_bert.py            (defaults are sized for CPU training)
  python train_bert.py --epochs 3 --train-size 6000 --batch-size 16
"""

import argparse
import copy
import json
import os
import random

import numpy as np
from tqdm import tqdm
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from transformers import (BertForSequenceClassification, BertTokenizerFast,
                          get_linear_schedule_with_warmup)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_CSV = os.path.join(BASE_DIR, "dataset", "twitter_sentiment.csv")
MODEL_DIR = os.path.join(BASE_DIR, "saved_bert_model")
GRAPHS_DIR = os.path.join(BASE_DIR, "graphs")
LOG_FILE = os.path.join(BASE_DIR, "training_log.txt")


def log(msg):
    """Print to the console and append to training_log.txt."""
    print(msg, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")

LABEL_NAMES = ["negative", "neutral", "positive"]
ID2LABEL = {i: name for i, name in enumerate(LABEL_NAMES)}
LABEL2ID = {name: i for i, name in enumerate(LABEL_NAMES)}

SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# 1. Dataset preparation
# ---------------------------------------------------------------------------
def prepare_dataset():
    """Download TweetEval sentiment and store it as a single CSV with
    text / sentiment columns (the format the GUI expects)."""
    if os.path.exists(DATASET_CSV):
        print(f"Dataset already exists: {DATASET_CSV}")
        return pd.read_csv(DATASET_CSV)

    from datasets import load_dataset
    print("Downloading TweetEval sentiment dataset ...")
    ds = load_dataset("cardiffnlp/tweet_eval", "sentiment")

    frames = []
    for split in ["train", "validation", "test"]:
        df = pd.DataFrame(ds[split])
        df["split"] = split
        frames.append(df)
    full = pd.concat(frames, ignore_index=True)
    full["sentiment"] = full["label"].map(ID2LABEL)
    full = full.rename(columns={"text": "text"})[["text", "sentiment", "label", "split"]]

    os.makedirs(os.path.dirname(DATASET_CSV), exist_ok=True)
    full.to_csv(DATASET_CSV, index=False)
    print(f"Saved {len(full)} tweets to {DATASET_CSV}")
    return full


def sample_split(df, split, size, seed=SEED):
    """Stratified subsample of one split so training stays CPU-feasible."""
    part = df[df["split"] == split]
    if size and size < len(part):
        part = (part.groupby("label", group_keys=False)
                    .apply(lambda g: g.sample(int(size * len(g) / len(part)) + 1,
                                              random_state=seed)))
        part = part.sample(frac=1, random_state=seed).head(size)
    return part.reset_index(drop=True)


class TweetDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=64):
        self.enc = tokenizer(list(texts), truncation=True, padding="max_length",
                             max_length=max_len, return_tensors="pt")
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {"input_ids": self.enc["input_ids"][idx],
                "attention_mask": self.enc["attention_mask"][idx],
                "labels": self.labels[idx]}


# ---------------------------------------------------------------------------
# 2. Training / evaluation loops
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, device, desc="Evaluating"):
    model.eval()
    losses, preds, golds = [], [], []
    for batch in tqdm(loader, desc=desc, ncols=100, leave=False):
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        losses.append(out.loss.item())
        preds.extend(out.logits.argmax(dim=-1).cpu().tolist())
        golds.extend(batch["labels"].cpu().tolist())
    return float(np.mean(losses)), accuracy_score(golds, preds), preds, golds


def train(args):
    set_seed()
    if os.path.exists(LOG_FILE):
        os.remove(LOG_FILE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    full = prepare_dataset()
    train_df = sample_split(full, "train", args.train_size)
    val_df = sample_split(full, "validation", args.val_size)
    test_df = sample_split(full, "test", args.test_size)
    log(f"Train: {len(train_df)}  Val: {len(val_df)}  Test: {len(test_df)}")

    tokenizer = BertTokenizerFast.from_pretrained(args.model_name)
    model = BertForSequenceClassification.from_pretrained(
        args.model_name, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID)
    model.to(device)

    train_loader = DataLoader(
        TweetDataset(train_df["text"], train_df["label"], tokenizer, args.max_len),
        batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(
        TweetDataset(val_df["text"], val_df["label"], tokenizer, args.max_len),
        batch_size=args.batch_size * 2)
    test_loader = DataLoader(
        TweetDataset(test_df["text"], test_df["label"], tokenizer, args.max_len),
        batch_size=args.batch_size * 2)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses, preds, golds = [], [], []
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", ncols=100)
        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            losses.append(out.loss.item())
            preds.extend(out.logits.argmax(dim=-1).cpu().tolist())
            golds.extend(batch["labels"].cpu().tolist())
            pbar.set_postfix(loss=f"{np.mean(losses[-50:]):.4f}")

        train_loss = float(np.mean(losses))
        train_acc = accuracy_score(golds, preds)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, device,
                                           desc=f"Validating epoch {epoch}")
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        log(f"Epoch {epoch}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        # ---- early stopping on validation loss --------------------------
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            patience_counter = 0
            log(f"  -> new best model (val_loss={val_loss:.4f})")
        else:
            patience_counter += 1
            log(f"  -> no improvement ({patience_counter}/{args.patience})")
            if patience_counter >= args.patience:
                log(f"Early stopping at epoch {epoch}; restoring best model "
                    f"from epoch {best_epoch}.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # -----------------------------------------------------------------------
    # 3. Final evaluation on the test split
    # -----------------------------------------------------------------------
    _, test_acc, test_preds, test_golds = evaluate(model, test_loader, device,
                                                   desc="Testing")
    precision, recall, f1, _ = precision_recall_fscore_support(
        test_golds, test_preds, average="macro")
    report = classification_report(test_golds, test_preds,
                                   target_names=LABEL_NAMES, digits=4)
    cm = confusion_matrix(test_golds, test_preds)
    log("\n=== Test results ===")
    log(f"Accuracy : {test_acc:.4f}")
    log(f"Precision: {precision:.4f} (macro)")
    log(f"Recall   : {recall:.4f} (macro)")
    log(f"F1-score : {f1:.4f} (macro)")
    log(report)
    log(f"Confusion matrix:\n{cm}")

    # -----------------------------------------------------------------------
    # 4. Save model + tokenizer
    # -----------------------------------------------------------------------
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    log(f"\nModel and tokenizer saved to {MODEL_DIR}")

    metrics = {
        "model_name": args.model_name,
        "epochs": args.epochs, "batch_size": args.batch_size,
        "learning_rate": args.lr, "max_len": args.max_len,
        "train_size": len(train_df), "val_size": len(val_df),
        "test_size": len(test_df),
        "test_accuracy": test_acc,
        "test_precision_macro": precision,
        "test_recall_macro": recall,
        "test_f1_macro": f1,
        "test_f1_weighted": f1_score(test_golds, test_preds, average="weighted"),
        "best_epoch": best_epoch,
        "history": history,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }
    with open(os.path.join(GRAPHS_DIR, "training_results.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    make_graphs(history, cm, full, model, tokenizer, device, args)
    log("All graphs saved to graphs/")
    log("TRAINING COMPLETE")


# ---------------------------------------------------------------------------
# 5. Required result graphs
# ---------------------------------------------------------------------------
def make_graphs(history, cm, full_df, model, tokenizer, device, args):
    os.makedirs(GRAPHS_DIR, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    # Training vs validation loss
    plt.figure(figsize=(7, 5))
    plt.plot(epochs, history["train_loss"], "o-", label="Training loss")
    plt.plot(epochs, history["val_loss"], "s-", label="Validation loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.xticks(list(epochs)); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, "loss_curve.png"), dpi=150)
    plt.close()

    # Training vs validation accuracy
    plt.figure(figsize=(7, 5))
    plt.plot(epochs, history["train_acc"], "o-", label="Training accuracy")
    plt.plot(epochs, history["val_acc"], "s-", label="Validation accuracy")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.xticks(list(epochs)); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, "accuracy_curve.png"), dpi=150)
    plt.close()

    # Confusion matrix
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar()
    plt.xticks(range(3), LABEL_NAMES); plt.yticks(range(3), LABEL_NAMES)
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title("Confusion Matrix (test set)")
    thresh = cm.max() / 2
    for i in range(3):
        for j in range(3):
            plt.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()

    # Class distribution of the dataset
    plt.figure(figsize=(7, 5))
    counts = full_df["sentiment"].value_counts().reindex(LABEL_NAMES)
    bars = plt.bar(counts.index, counts.values,
                   color=["#d9534f", "#f0ad4e", "#5cb85c"])
    for b in bars:
        plt.text(b.get_x() + b.get_width() / 2, b.get_height(),
                 f"{int(b.get_height())}", ha="center", va="bottom")
    plt.xlabel("Sentiment class"); plt.ylabel("Number of tweets")
    plt.title("Class Distribution of the Twitter Sentiment Dataset")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, "class_distribution.png"), dpi=150)
    plt.close()

    # Optional: prediction confidence chart for sample sentences
    samples = [
        "I absolutely love this new phone, best purchase ever!",
        "This is the worst service I have ever experienced.",
        "The meeting has been moved to 3pm tomorrow.",
        "Not sure how I feel about the update yet.",
        "What a fantastic goal, incredible game!",
    ]
    model.eval()
    with torch.no_grad():
        enc = tokenizer(samples, truncation=True, padding=True,
                        max_length=args.max_len, return_tensors="pt").to(device)
        probs = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()
    plt.figure(figsize=(9, 5))
    x = np.arange(len(samples))
    width = 0.25
    colors = ["#d9534f", "#f0ad4e", "#5cb85c"]
    for k, name in enumerate(LABEL_NAMES):
        plt.bar(x + (k - 1) * width, probs[:, k], width, label=name, color=colors[k])
    plt.xticks(x, [s[:28] + "..." for s in samples], rotation=20, ha="right", fontsize=8)
    plt.ylabel("Predicted probability")
    plt.title("Prediction Confidence for Sample Sentences")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, "prediction_confidence.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fine-tune BERT on Twitter sentiment")
    ap.add_argument("--model-name", default="bert-base-uncased")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--patience", type=int, default=1,
                    help="early stopping: stop after N epochs without "
                         "validation loss improvement")
    ap.add_argument("--train-size", type=int, default=6000,
                    help="stratified subsample of the train split (0 = all)")
    ap.add_argument("--val-size", type=int, default=1500)
    ap.add_argument("--test-size", type=int, default=2000)
    train(ap.parse_args())
