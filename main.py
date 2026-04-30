from src.train import train_model
from src.predict import predict_sentiment

if __name__ == "__main__":
    print("Training model...")
    train_model()

    print("\nTesting prediction...")
    sample_text = "I really love this product!"
    result = predict_sentiment(sample_text)

    print(f"Text: {sample_text}")
    print(f"Predicted Sentiment: {result}")