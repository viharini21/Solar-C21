from flask import Flask, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("solar_power_model.pkl")

@app.route("/")
def home():
    return "Solar Power Classification API Running"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    input_data = pd.DataFrame([data])
    prediction = model.predict(input_data)

    return jsonify({
        "predicted_category": str(prediction[0])
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
