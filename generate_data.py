import pandas as pd
import random

positive = [
    "I love this product",
    "Amazing experience",
    "Very happy with the service",
    "Excellent quality",
    "Fast delivery"
]

negative = [
    "Worst product ever",
    "Very bad experience",
    "Not satisfied",
    "Poor service",
    "Terrible quality"
]

neutral = [
    "It is okay",
    "Average product",
    "Nothing special",
    "Just normal",
    "Fine experience"
]

data = []

for _ in range(100):
    data.append([random.choice(positive), "positive"])
    data.append([random.choice(negative), "negative"])
    data.append([random.choice(neutral), "neutral"])

df = pd.DataFrame(data, columns=["text", "sentiment"])
df.to_csv("data/social_media_data.csv", index=False)

print("Dataset generated successfully!")