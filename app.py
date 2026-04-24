
from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import os

app = Flask(__name__)
CORS(app)

# Load files
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
le = pickle.load(open("label_encoder.pkl", "rb"))

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    if not data or "text" not in data:
        return jsonify({"prediction": "Invalid input"}), 400

    text = data["text"]

    text_vec = vectorizer.transform([text])
    pred = model.predict(text_vec)

    label = le.inverse_transform(pred)[0]

    return jsonify({"prediction": label})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)