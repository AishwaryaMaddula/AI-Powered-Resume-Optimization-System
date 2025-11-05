import gdown, zipfile, shutil
import joblib
import streamlit as st
import os
from transformers import BertTokenizer, BertForSequenceClassification

@st.cache_resource
def classical_model():
    if not os.path.exists("resume_category_model.pkl"):
        gdown.download("https://drive.google.com/uc?id=1jaK4M3GsUbjRnwTlIiOIMlbn7eqVvup-", "resume_category_model.pkl", quiet=False)
    if not os.path.exists("resume_vectorizer.pkl"):
        gdown.download("https://drive.google.com/uc?id=1AmkFsJTF9tJM07MLU9d2HA5gEYeFDaM5", "resume_vectorizer.pkl", quiet=False)
    if not os.path.exists("label_encoder.pkl"):
        gdown.download("https://drive.google.com/uc?id=15qZND5lvF3VZnxBma5NjXUz7t1t374eJ", "label_encoder.pkl", quiet=False)

    model = joblib.load("resume_category_model.pkl")
    vectorizer = joblib.load("resume_vectorizer.pkl")
    label_encoder = joblib.load("label_encoder.pkl")
    os.remove("resume_category_model.pkl")
    os.remove("resume_vectorizer.pkl")
    os.remove("label_encoder.pkl")
    return model, vectorizer, label_encoder

@st.cache_resource
def bert_model():
    if not os.path.exists("bert_resume_classifier") and not os.path.exists("bert_resume_classifier.zip"):
        gdown.download("https://drive.google.com/uc?id=1lJvlyuxDRwFl0gsXXBwZV__TppjRQ4Mc", "bert_resume_classifier.zip", quiet=False)
        with zipfile.ZipFile("bert_resume_classifier.zip", "r") as zip_ref:
            zip_ref.extractall()
    model = BertForSequenceClassification.from_pretrained("bert_resume_classifier")
    tokenizer = BertTokenizer.from_pretrained("bert_resume_classifier")
    label_encoder = joblib.load("bert_resume_classifier/bert_label_encoder.pkl")
    if os.path.exists("bert_resume_classifier.zip"):
        os.remove("bert_resume_classifier.zip")
    if os.path.exists("__MACOSX"):
        shutil.rmtree("__MACOSX")
    if os.path.exists("bert_resume_classifier"):
        shutil.rmtree("bert_resume_classifier")
    return model, tokenizer, label_encoder
