import pandas as pd
import string
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

def clean_text(text):
    text = text.lower()
    text = "".join([char for char in text if char not in string.punctuation])
    words = text.split()
    words = [word for word in words if word not in stopwords.words('english')]
    return " ".join(words)

def load_and_clean():
    df = pd.read_csv('data/social_media_data.csv')
    df['clean_text'] = df['text'].apply(clean_text)
    return df