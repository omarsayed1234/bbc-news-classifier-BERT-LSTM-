# bbc_news_streamlit.py
import streamlit as st
import numpy as np
import torch
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
from transformers import BertTokenizer, BertForSequenceClassification
import pandas as pd

# ======================
# Page Config
# ======================
st.set_page_config(
    page_title="BBC News Classification",
    page_icon="📰",
    layout="centered"
)

# ======================
# Sidebar
# ======================
st.sidebar.title("⚙️ Model Loader")
st.sidebar.info("Loading LSTM model...")
lstm_model = load_model("best_lstm_model.h5")

with open("tokenizer.pkl", "rb") as f:
    lstm_tokenizer = pickle.load(f)

with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

class_names = list(le.classes_)

st.sidebar.success("LSTM Loaded Successfully ✅")

st.sidebar.info("Loading BERT model...")
bert_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
bert_model = BertForSequenceClassification.from_pretrained("best_model")
bert_model.eval()
st.sidebar.success("BERT Loaded Successfully ✅")

# ======================
# Prediction Functions
# ======================
def predict_lstm(text):
    seq = lstm_tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=400, padding="post")
    preds = lstm_model.predict(padded, verbose=0)[0]
    return {class_names[i]: float(preds[i]) for i in range(len(class_names))}

def predict_bert(text):
    inputs = bert_tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt"
    )
    with torch.no_grad():
        outputs = bert_model(**inputs)
    probs = torch.softmax(outputs.logits, dim=1).numpy()[0]
    return {class_names[i]: float(probs[i]) for i in range(len(class_names))}

# ======================
# Main UI
# ======================
st.title("📰 BBC News Classification")
st.markdown(
    "Classify BBC news articles using **LSTM** or **BERT** models."
)

st.divider()

text_input = st.text_area(
    "📝 Enter news article text:",
    height=180,
    placeholder="Paste the news article here..."
)

model_choice = st.radio(
    "🤖 Choose Model:",
    ["LSTM", "BERT"],
    horizontal=True
)

# ======================
# Prediction Button
# ======================
if st.button("🔍 Predict", use_container_width=True):
    if not text_input.strip():
        st.warning("Please enter some text before predicting.")
    else:
        with st.spinner("Analyzing text..."):
            if model_choice == "LSTM":
                result = predict_lstm(text_input)
            else:
                result = predict_bert(text_input)

        # Sort results
        sorted_result = dict(sorted(result.items(), key=lambda x: x[1], reverse=True))

        # ======================
        # Results
        # ======================
        top_class = list(sorted_result.keys())[0]
        top_score = sorted_result[top_class]

        st.success(f"🏆 **Predicted Category:** {top_class} ({top_score:.2%})")

        st.subheader("📊 Classification Probabilities")

        df_vis = pd.DataFrame({
            "Category": sorted_result.keys(),
            "Probability": sorted_result.values()
        })

        st.bar_chart(
            df_vis.set_index("Category"),
            height=300
        )

        with st.expander("🔎 View raw probabilities"):
            st.dataframe(df_vis, use_container_width=True)
