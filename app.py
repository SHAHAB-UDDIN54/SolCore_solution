from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import joblib

app = Flask(__name__)
CORS(app)

# Load trained pipeline
model = joblib.load("car_price_model.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        # Build raw DataFrame directly matching model columns
        input_data = pd.DataFrame([{
            "Brand": data.get("brand"),
            "Model": data.get("model"),
            "Engine_cc": int(data.get("engine_cc")),
            "Color": data.get("color"),
            "Fuel_type": data.get("fuel_type")
        }])

        predicted_price = model.predict(input_data)[0]

        return jsonify({
            "status": "success",
            "predicted_price": round(float(predicted_price), 2)
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

if __name__ == "__main__":
    app.run(port=5000, debug=True)