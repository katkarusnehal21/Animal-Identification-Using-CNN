
import os
import uuid
import numpy as np
import tensorflow as tf

from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from PIL import Image

from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

# Load pretrained CNN model
model = MobileNetV2(weights="imagenet")

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

@app.route("/", methods=["GET", "POST"])
def index():

    result = None
    error = None
    image_url = None

    if request.method == "POST":

        file = request.files.get("animal_image")

        if not file or file.filename == "":
            error = "Please upload an image."

        elif file.filename.rsplit(".", 1)[-1].lower() not in ALLOWED_EXTENSIONS:
            error = "Please upload JPG, PNG or WEBP image."

        else:
            try:
                filename = secure_filename(file.filename)
                filename = uuid.uuid4().hex + "_" + filename

                path = os.path.join(UPLOAD_FOLDER, filename)
                file.save(path)

                image = Image.open(path).convert("RGB")
                image = image.resize((224, 224))

                image_array = np.array(image, dtype=np.float32)
                image_array = np.expand_dims(image_array, axis=0)
                image_array = preprocess_input(image_array)

                predictions = model.predict(
                    image_array, verbose=0
                )

                decoded = decode_predictions(
    predictions, top=10
)[0]

                # Only accept ImageNet animal categories
                animal_keywords = [
    "dog", "cat", "horse", "elephant",
    "lion", "tiger", "bear", "wolf",
    "fox", "deer", "cow", "sheep",
    "goat", "pig", "rabbit", "bird",
    "snake", "turtle", "fish", "monkey",
    "chimpanzee", "gorilla", "orangutan",
    "baboon", "ape", "primate", "zebra",
    "giraffe", "leopard", "cheetah",
    "kangaroo", "squirrel", "otter",
    "whale", "dolphin", "eagle", "owl",
    "penguin", "chicken", "duck", "fox",
    "crocodile", "lizard", "frog"
]

                animal_results = [
                    item for item in decoded
                    if any(word in item[1].lower()
                           for word in animal_keywords)
                ]

                if animal_results:
                    best = animal_results[0]
                    result = {
                        "animal": best[1].replace("_", " ").title(),
                        "confidence": round(float(best[2]) * 100, 2)
                    }
                else:
                    result = {
                        "animal": "Animal not confidently identified",
                        "confidence": 0
                    }

                image_url = "uploads/" + filename

            except Exception as e:
                error = "Image processing failed: " + str(e)

    return render_template(
        "index.html",
        result=result,
        error=error,
        image_url=image_url,
        model_ready=True
    )


if __name__ == "__main__":
    app.run(debug=True)
