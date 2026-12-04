# ML Animal Identification using CNN

A beginner-friendly Flask web application with a Convolutional Neural Network (CNN). Users upload an animal photo and the trained model predicts its class and confidence score.

## 1. Requirements
- Python 3.10 or 3.11 (recommended)
- VS Code
- Internet connection to install packages and download/create a dataset

## 2. Project structure
```text
ML_Animal_Identification_CNN/
├── app.py
├── train.py
├── requirements.txt
├── dataset/
│   ├── cat/
│   ├── dog/
│   ├── elephant/
│   └── horse/
├── models/                 # created after training
│   ├── animal_cnn.keras
│   └── class_names.txt
├── static/
│   ├── style.css
│   └── uploads/
└── templates/
    └── index.html
```

## 3. Prepare your dataset
Create one folder per animal class inside `dataset`. Put that animal's images inside its folder. Example:
- `dataset/cat/` — cat photos
- `dataset/dog/` — dog photos
- `dataset/elephant/` — elephant photos
- `dataset/horse/` — horse photos

Use a balanced dataset where possible. Aim for at least 100–300 varied images per class for a student prototype; more and better-quality images generally improve results. Use images you have permission to use. Do not put test images in the training folders if you want a truly independent test.

## 4. Run in VS Code
Open this folder in VS Code, then open Terminal.

### Windows PowerShell
```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python train.py
python app.py
```
If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

Open `http://127.0.0.1:5000` in your browser.

### macOS / Linux
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python train.py
python app.py
```

Training creates `models/animal_cnn.keras` and `models/class_names.txt`. Start the web app after training. If you change the classes or retrain, restart Flask so it reloads the model.

## 5. How it works
1. User uploads an image through the web UI.
2. Flask validates the file and reads it.
3. Pillow converts it to RGB and resizes it to 128 × 128.
4. Pixel values are converted to the 0–1 range.
5. The CNN extracts visual features using convolution and pooling layers.
6. Softmax outputs a probability for each animal class.
7. The UI displays the class with the highest probability and its confidence.

## 6. Important notes
- This is a multi-class image classifier: it predicts one class from the classes used during training.
- The confidence value is the model's softmax score, not a guarantee that the prediction is correct.
- It may still predict an animal for non-animal or unfamiliar images. Add an unknown/other class and evaluate with separate test images for a stronger project.
- TensorFlow installation depends on your operating system and Python version. If installation fails, use Python 3.10/3.11 in a fresh virtual environment and consult the official TensorFlow install guide.
