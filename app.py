from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd

app = Flask(__name__)
CORS(app)

# Load model and scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json["features"]
    df = pd.DataFrame([data], columns=[
        "mean radius", "mean texture", "mean perimeter", "mean area", "mean smoothness"
    ])
    scaled = scaler.transform(df)
    pred = model.predict(scaled)[0]
    probs = model.predict_proba(scaled)[0]

    return jsonify({
        "prediction": int(pred),
        "confidence_benign": round(probs[1], 2),
        "confidence_malignant": round(probs[0], 2)
    })

@app.route("/")
def home():
    return "Breast Cancer Prediction API is running!"
