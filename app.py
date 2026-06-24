from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("loan_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    data = request.json

    input_data = pd.DataFrame([data])

    prediction = model.predict(input_data)

    probability = model.predict_proba(input_data)

    risk_percent = round(max(probability[0]) * 100, 2)

    result = "Low Risk"

    if prediction[0] == 1:
        result = "High Risk"

    return jsonify({
        "prediction": result,
        "confidence": risk_percent
    })

if __name__ == "__main__":
    app.run(debug=True)