import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd
from src.predict import predict_sentiment

import streamlit as st
import pandas as pd
from src.predict import predict_sentiment

st.set_page_config(page_title="Sentiment Dashboard", layout="wide")

st.title("📊 Social Media Sentiment Analysis Dashboard")

# Input box
st.subheader("🔍 Analyze New Text")
user_input = st.text_input("Enter your text:")

if st.button("Analyze Sentiment"):
    if user_input:
        result = predict_sentiment(user_input)
        st.success(f"Predicted Sentiment: {result}")
    else:
        st.warning("Please enter text!")

# Dataset visualization
st.subheader("📈 Dataset Sentiment Distribution")

df = pd.read_csv('data/social_media_data.csv')
sentiment_counts = df['sentiment'].value_counts()

st.bar_chart(sentiment_counts)

# Show raw data
with st.expander("📄 Show Dataset"):
    st.write(df.head(50))