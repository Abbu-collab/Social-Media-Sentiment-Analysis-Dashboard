import pickle

def load_model():
    model = pickle.load(open('models/model.pkl', 'rb'))
    vectorizer = pickle.load(open('models/vectorizer.pkl', 'rb'))
    return model, vectorizer

def predict_sentiment(text):
    model, vectorizer = load_model()
    vec = vectorizer.transform([text])
    prediction = model.predict(vec)[0]
    return prediction