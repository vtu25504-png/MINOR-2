from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load model and tools
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
le = pickle.load(open("label_encoder.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def home():
    best_crop = None
    confidence = None

    if request.method == "POST":
        n = float(request.form["nitrogen"])
        p = float(request.form["phosphorus"])
        k = float(request.form["potassium"])

        data = np.array([[n, p, k]])
        data = scaler.transform(data)

        prediction = model.predict(data)
        best_crop = le.inverse_transform(prediction)[0]

        probs = model.predict_proba(data)
        confidence = round(max(probs[0]) * 100, 2)

    return render_template("index.html", best_crop=best_crop, confidence=confidence)

if __name__ == "__main__":
    app.run(debug=True)