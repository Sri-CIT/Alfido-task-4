import joblib

# Load Model and Vectorizer
model = joblib.load("sentiment_model.py")
vectorizer = joblib.load("vectorizer.pkl")

# Test Input
sample_text = ["I am feeling great today!"]

# Convert text to numeric format
X_new = vectorizer.transform(sample_text)

# Predict
prediction = model.predict(X_new)

print("Input:", sample_text[0])
print("Prediction:", prediction[0])
