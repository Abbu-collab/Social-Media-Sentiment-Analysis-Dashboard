import pandas as pd
import matplotlib.pyplot as plt

def plot_sentiment_distribution():
    df = pd.read_csv('data/social_media_data.csv')

    counts = df['sentiment'].value_counts()

    plt.figure()
    counts.plot(kind='bar')
    plt.title("Sentiment Distribution")
    plt.xlabel("Sentiment")
    plt.ylabel("Count")

    plt.savefig("outputs/sentiment_distribution.png")
    plt.close()

    print("Visualization saved!")

if __name__ == "__main__":
    plot_sentiment_distribution()