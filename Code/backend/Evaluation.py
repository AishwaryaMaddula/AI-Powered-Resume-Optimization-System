import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import plotly.graph_objects as go
import gdown, os

gdown.download("https://drive.google.com/uc?id=1TW_WtRhiQhi0Xg0fAd1UsVy_Bef3Fl2B", "bert_preds.npy", quiet=False)
bert_preds = np.load("bert_preds.npy")
gdown.download("https://drive.google.com/uc?id=1w9-MvNhyG3Y65-UEDTWmJrxGLPwbjXn4", "bert_labels.npy", quiet=False)
bert_labels = np.load("bert_labels.npy")
gdown.download("https://drive.google.com/uc?id=1E-avwtZT0fuImvWvqBBDFh6l3z-orfth", "classical_preds.npy", quiet=False)
classical_preds = np.load("classical_preds.npy")
gdown.download("https://drive.google.com/uc?id=1ZbsYKdnnDA6T2rm2s5vsLMhTpk3_fTDS", "classical_labels.npy", quiet=False)
classical_labels = np.load("classical_labels.npy")

def evaluate(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average='weighted', zero_division=0),
        "recall": recall_score(y_true, y_pred, average='weighted', zero_division=0),
        "f1": f1_score(y_true, y_pred, average='weighted', zero_division=0)
    }

bert_scores = evaluate(bert_labels, bert_preds)
classical_scores = evaluate(classical_labels, classical_preds)

metrics = list(bert_scores.keys())
bert_vals = list(bert_scores.values())
classical_vals = list(classical_scores.values())

fig = go.Figure(data=[
    go.Bar(name='BERT Model', x=metrics, y=bert_vals),
    go.Bar(name='Classical Model', x=metrics, y=classical_vals)
])

fig.update_layout(
    title="BERT vs Classical Model Performance",
    barmode='group',
    yaxis=dict(title="Score"),
    xaxis=dict(title="Metric"),
    height=500
)

fig.show()

if os.path.exists("bert_preds.npy"):
    os.remove("bert_preds.npy")
if os.path.exists("bert_labels.npy"):
    os.remove("bert_labels.npy")
if os.path.exists("classical_preds.npy"):
    os.remove("classical_preds.npy")
if os.path.exists("classical_labels.npy"):
    os.remove("classical_labels.npy")