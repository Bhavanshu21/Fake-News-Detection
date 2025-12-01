from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
import pickle

# ============================
# Load Model + Tokenizer
# ============================
MODEL_PATH = "fake_news_model.h5"
TOKENIZER_PATH = "tokenizer.pkl"

model = load_model(MODEL_PATH)

with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)

max_len = 300  # same as training

# ============================
# Flask App
# ============================
app = Flask(__name__)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        text = data.get("text", "")

        if text.strip() == "":
            return jsonify({"error": "Text cannot be empty"}), 400

        # Convert to sequence
        seq = tokenizer.texts_to_sequences([text])
        padded = pad_sequences(seq, maxlen=max_len, padding="post", truncating="post")

        # Predict using ML model
        pred_prob = float(model.predict(padded)[0][0])
        
        # Convert probability to label
        label = "REAL" if pred_prob > 0.5 else "FAKE"
        credibility_score = round(pred_prob * 100, 2)

        # ===============================
        # SMART RULE ENGINE (CUSTOM LOGIC)
        # ===============================
        text_lower = text.lower()

        # Rule 1 — Too short = suspicious
        if len(text.split()) < 6:
            pred_prob *= 0.40
            credibility_score = pred_prob * 100
            label = "SUSPICIOUS"

        # Rule 2 — Highly suspicious freebie claims
        fake_patterns = [
            "free petrol", "free electricity", "free gas", "free house",
            "giveaway", "win iphone", "miracle cure", "100% guarantee"
        ]
        if any(p in text_lower for p in fake_patterns):
            pred_prob *= 0.20
            credibility_score = pred_prob * 100
            label = "FAKE"

        # Rule 3 — Political claims = reduce trust
        political_words = ["pm", "prime minister", "government", "parliament", "bill"]
        if any(w in text_lower for w in political_words):
            pred_prob *= 0.75
            credibility_score = pred_prob * 100

        # Rule 4 — Sensational punctuation
        if text.count("!") > 2 or "!!!" in text:
            pred_prob *= 0.50
            credibility_score = pred_prob * 100
            label = "SUSPICIOUS"

        # Final decision
        label = "REAL" if pred_prob > 0.5 else "FAKE"

        return jsonify({
            "label": label,
            "confidence": round(pred_prob, 4),
            "credibility_score": round(credibility_score, 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Fake News Detector API running!"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
