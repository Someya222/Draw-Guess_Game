import base64
import io
import json

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Model and labels come from train_colab.py (put them in this folder)
model = load_model("model.h5")
with open("labels.json") as f:
    LABELS = json.load(f)


@app.route("/")
def index():
    return render_template("index.html", labels=LABELS)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    img_data = data["image"].split(",")[1]          # strip "data:image/png;base64,"
    img = Image.open(io.BytesIO(base64.b64decode(img_data)))

    # Canvas is a transparent PNG with black strokes -> use alpha as the drawing
    img = img.convert("RGBA")
    alpha = img.split()[3]
    bbox = alpha.getbbox()
    if bbox is None:                                 # nothing drawn
        return jsonify({"predictions": []})

    # Crop to the drawing, pad to a square, then shrink to 28x28 (like Quick Draw)
    alpha = alpha.crop(bbox)
    side = max(alpha.size)
    padded = Image.new("L", (side, side), 0)
    padded.paste(alpha, ((side - alpha.width) // 2, (side - alpha.height) // 2))
    padded = ImageOps.expand(padded, border=int(side * 0.1), fill=0)
    small = padded.resize((28, 28), Image.LANCZOS)

    x = np.array(small, dtype="float32") / 255.0
    x = x.reshape(1, 28, 28, 1)

    probs = model.predict(x, verbose=0)[0]
    top = np.argsort(probs)[::-1][:3]
    result = [{"label": LABELS[i], "confidence": round(float(probs[i]) * 100, 1)}
              for i in top]
    return jsonify({"predictions": result})


if __name__ == "__main__":
    app.run(debug=True)
