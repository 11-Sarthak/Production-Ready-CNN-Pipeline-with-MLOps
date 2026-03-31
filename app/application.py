# application.py

import os
import cv2
import numpy as np
import mlflow
import mlflow.tensorflow
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from tensorflow.keras.models import load_model
import time
import psutil
import csv

# ----------------------------
# Disease mapping
# ----------------------------
disease_map = {
    "Pepper__bell___Bacterial_spot": "Pepper Bacterial Spot",
    "Pepper__bell___healthy": "Pepper Healthy",
    "Potato___Early_blight": "Potato Early Blight",
    "Potato___Late_blight": "Potato Late Blight",
    "Potato___healthy": "Potato Healthy",
    "Tomato_Bacterial_spot": "Tomato Bacterial Spot",
    "Tomato_Early_blight": "Tomato Early Blight",
    "Tomato_Late_blight": "Tomato Late Blight",
    "Tomato_Leaf_Mold": "Tomato Leaf Mold",
    "Tomato_Septoria_leaf_spot": "Tomato Septoria Leaf Spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Tomato Spider Mites",
    "Tomato__Target_Spot": "Tomato Target Spot",
    "Tomato__Tomato_Yellow_Leaf_Curl_Virus": "Tomato Yellow Leaf Curl Virus",
    "Tomato__Tomato_mosaic_virus": "Tomato Mosaic Virus",
    "Tomato_healthy": "Tomato Healthy"
}

disease_labels = list(disease_map.values())
img_size = 64

# ----------------------------
# Load the model
# ----------------------------
model_path = r"C:\Users\sarth\Downloads\mlops\model_fixed.h5"
model = load_model(model_path, compile=False)

# ----------------------------
# MLflow setup
# ----------------------------
mlflow.set_tracking_uri(r"sqlite:///C:\Users\sarth\Downloads\mlops\mlflow.db")
mlflow.set_experiment("plant_disease_experiment")
mlflow.tensorflow.autolog()  # automatically logs parameters, metrics, and model

# ----------------------------
# FastAPI setup
# ----------------------------
app = FastAPI(title="Plant Disease Detector with MLflow Tracking")

@app.get("/")
def root():
    return {"message": "Plant Disease Detection API with MLflow tracking is running!"}

# ----------------------------
# Monitoring functions
# ----------------------------
def log_prediction(image_name, predicted_label, confidence, logfile="predictions_log.csv"):
    """Log prediction info to CSV file."""
    with open(logfile, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([time.time(), image_name, predicted_label, confidence])

def measure_inference(func, *args, **kwargs):
    """Measure inference latency and memory usage."""
    start = time.time()
    result = func(*args, **kwargs)
    end = time.time()
    
    latency = end - start
    memory = psutil.Process().memory_info().rss / (1024 * 1024)  # MB
    print(f"Latency: {latency:.4f}s | Memory: {memory:.2f} MB")
    
    return result, latency, memory

# ----------------------------
# Prediction endpoint
# ----------------------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Read image file as bytes
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        return JSONResponse({"error": "Invalid image"}, status_code=400)

    # Preprocess image
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (img_size, img_size))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=(0, -1))  # shape (1, H, W, 1)

    # ----------------------------
    # Use measure_inference to get latency/memory
    # ----------------------------
    def model_predict(x):
        return model.predict(x)
    
    preds, latency, memory = measure_inference(model_predict, img)

    # Get predicted class
    pred_idx = int(np.argmax(preds, axis=1)[0])
    pred_label = disease_labels[pred_idx]
    confidence = float(np.max(preds))

    # ----------------------------
    # Log prediction to CSV
    # ----------------------------
    log_prediction(file.filename, pred_label, confidence)

    # ----------------------------
    # MLflow tracking
    # ----------------------------
    with mlflow.start_run():
        mlflow.log_metric("confidence", confidence)
        mlflow.log_param("predicted_label", pred_label)

    return {
        "prediction": pred_label,
        "confidence": confidence,
        "latency": latency,
        "memory": memory
    }

# ----------------------------
# To run the API:
# uvicorn application:app --host 0.0.0.0 --port 8000
# ----------------------------