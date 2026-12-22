import json
import os
import pickle
import re
import contractions
import emoji
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
import torch
from datasets import Dataset
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Bidirectional, Dense, Dropout, Embedding, LSTM, SimpleRNN
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_TRAIN = os.path.join(BASE_DIR, "Corona_NLP_train.csv")
DATA_TEST = os.path.join(BASE_DIR, "Corona_NLP_test.csv")
SAVE_DIR = os.path.join(BASE_DIR, "saved_models")
os.makedirs(SAVE_DIR, exist_ok=True)

for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
    nltk.download(pkg, quiet=True)

negations = {"not", "no", "nor", "neither", "never", "n't"}
stop_words = set(stopwords.words("english")) - negations
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"@\w+", "", text)
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = contractions.fix(text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    return " ".join(lemmatizer.lemmatize(w) for w in tokens if w not in stop_words and len(w) > 1)

def prepare_df(path):
    df = pd.read_csv(path, encoding="ISO-8859-1")
    df = df[["OriginalTweet", "Sentiment"]].rename(columns={"OriginalTweet": "Text", "Sentiment": "Label"})
    df = df.dropna(subset=["Text", "Label"]).drop_duplicates().reset_index(drop=True)
    df = df[df["Label"] != "Irrelevant"].copy()
    mapping = {
        "Extremely Negative": "Negative",
        "Negative": "Negative",
        "Neutral": "Neutral",
        "Positive": "Positive",
        "Extremely Positive": "Positive",
    }
    df["Label"] = df["Label"].map(mapping)
    df["clean_text"] = df["Text"].apply(clean_text)
    return df

def evaluate_model(name, y_true, y_pred, labels):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
    print(classification_report(y_true, y_pred, target_names=labels, zero_division=0))
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"cm_{name.lower().replace(' ', '_')}.png"))
    plt.close()
    return {"Model": name, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1}

def main():
    df_train = prepare_df(DATA_TRAIN)
    le = LabelEncoder()
    y_all = le.fit_transform(df_train["Label"])
    labels = list(le.classes_)

    X_tr_raw, X_val_raw, X_tr_cln, X_val_cln, y_tr, y_val = train_test_split(
        df_train["Text"].tolist(),
        df_train["clean_text"].tolist(),
        y_all,
        test_size=0.2,
        stratify=y_all,
        random_state=42,
    )

    max_words = 20000
    max_len = 100
    tok = Tokenizer(num_words=max_words, oov_token="<OOV>")
    tok.fit_on_texts(X_tr_cln)
    X_tr_seq = pad_sequences(tok.texts_to_sequences(X_tr_cln), maxlen=max_len, padding="post", truncating="post")
    X_val_seq = pad_sequences(tok.texts_to_sequences(X_val_cln), maxlen=max_len, padding="post", truncating="post")

    results = []
    es = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)

    rnn = Sequential([
        Embedding(max_words, 64),
        SimpleRNN(64),
        Dropout(0.3),
        Dense(3, activation="softmax"),
    ])
    rnn.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    rnn.fit(X_tr_seq, y_tr, validation_data=(X_val_seq, y_val), epochs=3, batch_size=64, callbacks=[es], verbose=1)
    rnn_pred = np.argmax(rnn.predict(X_val_seq, verbose=0), axis=1)
    results.append(evaluate_model("Simple RNN", y_val, rnn_pred, labels))
    rnn.save(os.path.join(SAVE_DIR, "rnn_model.keras"))

    lstm = Sequential([
        Embedding(max_words, 128),
        Bidirectional(LSTM(64)),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(3, activation="softmax"),
    ])
    lstm.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    lstm.fit(X_tr_seq, y_tr, validation_data=(X_val_seq, y_val), epochs=5, batch_size=64, callbacks=[es], verbose=1)
    lstm_pred = np.argmax(lstm.predict(X_val_seq, verbose=0), axis=1)
    results.append(evaluate_model("BiLSTM", y_val, lstm_pred, labels))
    lstm.save(os.path.join(SAVE_DIR, "lstm_model.keras"))

    with open(os.path.join(SAVE_DIR, "label_encoder.pkl"), "wb") as f:
        pickle.dump(le, f)
    with open(os.path.join(SAVE_DIR, "keras_tokenizer.pkl"), "wb") as f:
        pickle.dump(tok, f)
    with open(os.path.join(SAVE_DIR, "sequence_config.json"), "w", encoding="utf-8") as f:
        json.dump({"max_words": max_words, "max_len": max_len, "labels": labels}, f, indent=2)

    bert_name = "distilbert-base-uncased"
    bert_tok = AutoTokenizer.from_pretrained(bert_name)
    bert_model = AutoModelForSequenceClassification.from_pretrained(bert_name, num_labels=3)

    def encode_texts(texts):
        return bert_tok(texts, truncation=True, padding="max_length", max_length=128)

    tr_enc = encode_texts(X_tr_raw)
    val_enc = encode_texts(X_val_raw)
    tr_ds = Dataset.from_dict({**tr_enc, "label": y_tr})
    val_ds = Dataset.from_dict({**val_enc, "label": y_val})

    bert_dir = os.path.join(SAVE_DIR, "bert_sentiment_model")
    args = TrainingArguments(
        output_dir=bert_dir,
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=3,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        report_to="none",
    )

    def compute_metrics(eval_pred):
        logits, y_true = eval_pred
        preds = np.argmax(logits, axis=1)
        return {
            "accuracy": accuracy_score(y_true, preds),
            "f1": f1_score(y_true, preds, average="weighted"),
        }

    trainer = Trainer(
        model=bert_model,
        args=args,
        train_dataset=tr_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    val_logits = trainer.predict(val_ds).predictions
    bert_pred = np.argmax(val_logits, axis=1)
    results.append(evaluate_model("DistilBERT", y_val, bert_pred, labels))
    trainer.save_model(bert_dir)
    bert_tok.save_pretrained(bert_dir)

    comp_df = pd.DataFrame(results)
    comp_df.to_csv(os.path.join(SAVE_DIR, "model_comparison.csv"), index=False)
    print("\n=== Summary ===")
    print(comp_df.to_string(index=False))

if __name__ == "__main__":
    main()
