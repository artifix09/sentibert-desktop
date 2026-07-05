"""
NLP Lab - Assignment 03
PyQt5 GUI for BERT-based Twitter Sentiment Analysis
===================================================
Features (as required by the assignment):
  * Load Model button   - folder dialog, loads the saved BERT model/tokenizer
  * Load Dataset button - file dialog, loads the Twitter CSV into a table
  * Dataset view        - tweets shown in a clickable table
  * Click a tweet       - it is sent to the model and the sentiment is shown
  * Manual text input   - type any sentence and press Predict
  * Prediction box      - shows the predicted class + confidence bars
  * Status messages     - show whether model / dataset loaded successfully

Run:  python app.py
"""

import os
import sys

import pandas as pd
import torch
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (QApplication, QFileDialog, QFrame, QHBoxLayout,
                             QHeaderView, QLabel, QMainWindow, QMessageBox,
                             QProgressBar, QPushButton, QSplitter,
                             QTableWidget, QTableWidgetItem, QTextEdit,
                             QVBoxLayout, QWidget)

LABEL_COLORS = {"positive": "#2ecc71", "negative": "#e74c3c", "neutral": "#f39c12"}


# ---------------------------------------------------------------------------
# Background workers (keep the GUI responsive)
# ---------------------------------------------------------------------------
class ModelLoader(QThread):
    finished = pyqtSignal(object, object, str)   # model, tokenizer, error

    def __init__(self, folder):
        super().__init__()
        self.folder = folder

    def run(self):
        try:
            from transformers import (AutoModelForSequenceClassification,
                                      AutoTokenizer)
            tokenizer = AutoTokenizer.from_pretrained(self.folder)
            model = AutoModelForSequenceClassification.from_pretrained(self.folder)
            model.eval()
            self.finished.emit(model, tokenizer, "")
        except Exception as e:
            self.finished.emit(None, None, str(e))


class Predictor(QThread):
    finished = pyqtSignal(str, str, dict, str)   # text, label, probs, error

    def __init__(self, model, tokenizer, text):
        super().__init__()
        self.model, self.tokenizer, self.text = model, tokenizer, text

    def run(self):
        try:
            enc = self.tokenizer(self.text, truncation=True, max_length=128,
                                 return_tensors="pt")
            with torch.no_grad():
                logits = self.model(**enc).logits
            probs = torch.softmax(logits, dim=-1)[0]
            id2label = self.model.config.id2label
            scores = {id2label[i]: float(probs[i]) for i in range(len(probs))}
            label = max(scores, key=scores.get)
            self.finished.emit(self.text, label, scores, "")
        except Exception as e:
            self.finished.emit(self.text, "", {}, str(e))


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------
class SentimentApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model = None
        self.tokenizer = None
        self.df = None
        self.worker = None
        self.setWindowTitle("BERT Twitter Sentiment Analyzer - NLP Assignment 03")
        self.resize(1180, 720)
        self._build_ui()
        self._apply_style()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 14, 16, 10)
        root.setSpacing(12)

        # --- header bar -------------------------------------------------
        header = QHBoxLayout()
        title = QLabel("🐦  BERT Twitter Sentiment Analyzer")
        title.setObjectName("title")
        header.addWidget(title)
        header.addStretch()

        self.btn_load_model = QPushButton("📁  Load Model")
        self.btn_load_model.clicked.connect(self.load_model)
        self.btn_load_dataset = QPushButton("📄  Load Dataset")
        self.btn_load_dataset.clicked.connect(self.load_dataset)
        header.addWidget(self.btn_load_model)
        header.addWidget(self.btn_load_dataset)
        root.addLayout(header)

        # --- status chips -------------------------------------------------
        chips = QHBoxLayout()
        self.model_chip = QLabel("●  Model: not loaded")
        self.model_chip.setObjectName("chipBad")
        self.data_chip = QLabel("●  Dataset: not loaded")
        self.data_chip.setObjectName("chipBad")
        chips.addWidget(self.model_chip)
        chips.addWidget(self.data_chip)
        chips.addStretch()
        root.addLayout(chips)

        # --- main splitter: dataset table | prediction panel --------------
        splitter = QSplitter(Qt.Horizontal)

        # left: dataset table
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lbl = QLabel("Dataset — click any tweet to predict its sentiment")
        lbl.setObjectName("section")
        lv.addWidget(lbl)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Tweet", "Label (dataset)"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setWordWrap(False)
        self.table.cellClicked.connect(self.tweet_clicked)
        lv.addWidget(self.table)
        splitter.addWidget(left)

        # right: prediction panel
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(8, 0, 0, 0)

        sec = QLabel("Prediction")
        sec.setObjectName("section")
        rv.addWidget(sec)

        card = QFrame()
        card.setObjectName("card")
        cv = QVBoxLayout(card)

        self.selected_text = QLabel("Click a tweet on the left, or type a "
                                    "sentence below and press Predict.")
        self.selected_text.setWordWrap(True)
        self.selected_text.setObjectName("selectedText")
        cv.addWidget(self.selected_text)

        self.result_label = QLabel("—")
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setObjectName("result")
        cv.addWidget(self.result_label)

        # confidence bars
        self.bars = {}
        for name in ["negative", "neutral", "positive"]:
            row = QHBoxLayout()
            tag = QLabel(name.capitalize())
            tag.setFixedWidth(70)
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setValue(0)
            bar.setTextVisible(True)
            bar.setFormat("0.0 %")
            bar.setObjectName(f"bar_{name}")
            bar.setStyleSheet(
                f"QProgressBar::chunk {{ background: {LABEL_COLORS[name]}; "
                f"border-radius: 4px; }}")
            row.addWidget(tag)
            row.addWidget(bar)
            cv.addLayout(row)
            self.bars[name] = bar

        rv.addWidget(card)

        # manual input
        sec2 = QLabel("Manual input")
        sec2.setObjectName("section")
        rv.addWidget(sec2)
        self.input_box = QTextEdit()
        self.input_box.setPlaceholderText("Type a sentence here, e.g. "
                                          "\"I love this movie!\"")
        self.input_box.setFixedHeight(90)
        rv.addWidget(self.input_box)

        self.btn_predict = QPushButton("🔮  Predict Sentiment")
        self.btn_predict.setObjectName("predictBtn")
        self.btn_predict.clicked.connect(self.predict_manual)
        rv.addWidget(self.btn_predict)
        rv.addStretch()

        splitter.addWidget(right)
        splitter.setSizes([680, 460])
        root.addWidget(splitter, 1)

        self.setCentralWidget(central)
        self.statusBar().showMessage(
            "Ready — load the saved BERT model and the Twitter dataset CSV.")

    def _apply_style(self):
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #171c26; color: #e8ecf3;
                                   font-family: 'Segoe UI'; font-size: 13px; }
            QLabel#title { font-size: 20px; font-weight: 700; color: #ffffff; }
            QLabel#section { font-size: 13px; font-weight: 600; color: #8fa3c0;
                             margin-top: 4px; }
            QLabel#chipBad  { color: #e74c3c; font-weight: 600;
                              background: #22293a; border-radius: 10px;
                              padding: 4px 12px; }
            QLabel#chipGood { color: #2ecc71; font-weight: 600;
                              background: #22293a; border-radius: 10px;
                              padding: 4px 12px; }
            QPushButton { background: #2d3a52; border: 1px solid #3d4d6b;
                          border-radius: 8px; padding: 8px 18px;
                          font-weight: 600; color: #e8ecf3; }
            QPushButton:hover { background: #3a4a68; }
            QPushButton:disabled { color: #6b7688; background: #232a38; }
            QPushButton#predictBtn { background: #4361ee; border: none;
                                     padding: 10px; font-size: 14px; }
            QPushButton#predictBtn:hover { background: #5273f5; }
            QTableWidget { background: #1e2432; border: 1px solid #2c3548;
                           border-radius: 8px; gridline-color: #2c3548;
                           selection-background-color: #3a4a68; }
            QHeaderView::section { background: #232b3d; color: #8fa3c0;
                                   border: none; padding: 6px; font-weight: 600; }
            QFrame#card { background: #1e2432; border: 1px solid #2c3548;
                          border-radius: 10px; }
            QLabel#selectedText { color: #b9c4d6; font-style: italic; }
            QLabel#result { font-size: 30px; font-weight: 800; padding: 10px; }
            QTextEdit { background: #1e2432; border: 1px solid #2c3548;
                        border-radius: 8px; padding: 6px; }
            QProgressBar { background: #232b3d; border: none; border-radius: 4px;
                           height: 16px; text-align: center; color: #e8ecf3;
                           font-size: 11px; }
            QStatusBar { background: #12161f; color: #8fa3c0; }
        """)

    # ------------------------------------------------------------ actions
    def load_model(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Select the saved BERT model folder",
            os.path.dirname(os.path.abspath(__file__)))
        if not folder:
            return
        self.btn_load_model.setEnabled(False)
        self.statusBar().showMessage(f"Loading model from {folder} ...")
        self.loader = ModelLoader(folder)
        self.loader.finished.connect(self._model_loaded)
        self.loader.start()

    def _model_loaded(self, model, tokenizer, error):
        self.btn_load_model.setEnabled(True)
        if error:
            QMessageBox.critical(self, "Model load failed", error)
            self.statusBar().showMessage("Model loading failed.")
            return
        self.model, self.tokenizer = model, tokenizer
        self.model_chip.setText("●  Model: loaded ✓")
        self.model_chip.setObjectName("chipGood")
        self._apply_style()
        self.statusBar().showMessage("Model and tokenizer loaded successfully.")

    def load_dataset(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select the Twitter sentiment CSV",
            os.path.dirname(os.path.abspath(__file__)),
            "CSV files (*.csv)")
        if not path:
            return
        try:
            df = pd.read_csv(path)
        except Exception as e:
            QMessageBox.critical(self, "Dataset load failed", str(e))
            return

        # find the text and label columns
        text_col = next((c for c in df.columns
                         if c.lower() in ("text", "tweet", "tweets", "sentence")), None)
        label_col = next((c for c in df.columns
                          if c.lower() in ("sentiment", "label", "labels",
                                           "airline_sentiment", "target")), None)
        if text_col is None:
            QMessageBox.critical(self, "Dataset load failed",
                                 "No tweet/text column found in the CSV.")
            return

        self.df = df
        show = df.head(500)   # keep the table snappy
        self.table.setRowCount(len(show))
        for i, (_, row) in enumerate(show.iterrows()):
            self.table.setItem(i, 0, QTableWidgetItem(str(row[text_col])))
            label_val = str(row[label_col]) if label_col else ""
            item = QTableWidgetItem(label_val)
            item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(i, 1, item)
        self.data_chip.setText(f"●  Dataset: {len(df)} tweets loaded ✓ "
                               f"(showing {len(show)})")
        self.data_chip.setObjectName("chipGood")
        self._apply_style()
        self.statusBar().showMessage(
            f"Dataset loaded: {os.path.basename(path)} — {len(df)} rows.")

    # --------------------------------------------------------- prediction
    def tweet_clicked(self, row, _col):
        item = self.table.item(row, 0)
        if item:
            self._predict(item.text())

    def predict_manual(self):
        text = self.input_box.toPlainText().strip()
        if not text:
            QMessageBox.information(self, "Empty input",
                                    "Please type a sentence first.")
            return
        self._predict(text)

    def _predict(self, text):
        if self.model is None:
            QMessageBox.warning(self, "No model",
                                "Please load the saved BERT model first "
                                "(Load Model button).")
            return
        self.selected_text.setText(f"“{text}”")
        self.result_label.setText("…")
        self.statusBar().showMessage("Predicting ...")
        self.worker = Predictor(self.model, self.tokenizer, text)
        self.worker.finished.connect(self._show_prediction)
        self.worker.start()

    def _show_prediction(self, text, label, scores, error):
        if error:
            QMessageBox.critical(self, "Prediction failed", error)
            self.statusBar().showMessage("Prediction failed.")
            return
        color = LABEL_COLORS.get(label.lower(), "#e8ecf3")
        self.result_label.setText(label.upper())
        self.result_label.setStyleSheet(
            f"font-size: 30px; font-weight: 800; padding: 10px; color: {color};")
        for name, bar in self.bars.items():
            p = scores.get(name, 0.0)
            bar.setValue(int(p * 1000))
            bar.setFormat(f"{p * 100:.1f} %")
        self.statusBar().showMessage(
            f"Prediction: {label} ({scores.get(label, 0) * 100:.1f}% confidence)")


def main():
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    win = SentimentApp()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
