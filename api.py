from flask import Flask, request, jsonify
import joblib, json, os, pandas as pd

app = Flask(__name__)
model = joblib.load("models/model.pkl")
info = json.load(open("models/feature_info.json"))

@app.get("/")
def home():
    return jsonify({"message": "Genetic Disorder Classification API", "endpoint": "/predict"})

@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Send a JSON object of feature values."}), 400
    missing = [f for f in info["features"] if f not in data]
    if missing:
        return jsonify({"error": "Missing features", "missing": missing}), 400
    df = pd.DataFrame([{f: data[f] for f in info["features"]}])
    prediction = model.predict(df)[0]
    result = {"prediction": str(prediction)}
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(df)[0]
        result["probabilities"] = {str(c): float(v) for c, v in zip(model.named_steps["classifier"].classes_, p)}
    return jsonify(result)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
