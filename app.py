import streamlit as st
from tensorflow.keras.models import load_model
import tensorflow as tf
import numpy as np
import pickle

TF_ENABLE_ONEDNN_OPTS=0
# Load your Keras/TensorFlow model
MODEL_PATH = 'Review_model.h5'
model = load_model(MODEL_PATH)

# Load tokenizer if your model expects tokenized/padded input
TOKENIZER_PATH = 'tokenizer.pkl'
with open(TOKENIZER_PATH, 'rb') as f:
    tokenizer = pickle.load(f)

def preprocess_review(review):
    # Tokenize and pad the input review
    sequence = tokenizer.texts_to_sequences([review])
    padded = tf.keras.preprocessing.sequence.pad_sequences(sequence, maxlen=200)  # Change maxlen if needed
    return padded

def predict_review(review):
    processed = preprocess_review(review)
    pred = model.predict(processed)
    # For binary classification (sigmoid output)
    if pred[0][0] > 0.5:
        return "Positive"
    else:
        return "Negative"

# Streamlit UI
st.title("Review Sentiment Prediction")
st.header("Check Your Review")

review_input = st.text_area("Enter a review to check:")

if st.button("Predict"):
    if review_input.strip() == "":
        st.warning("Please enter a review.")
    else:
        prediction = predict_review(review_input)
        st.success(f"Prediction: {prediction}")
