# mlflow_log.py
import mlflow
import mlflow.keras
from tensorflow.keras.models import load_model

# -------------------------------
# CONFIG
# -------------------------------
MODEL_PATH = "model_fixed.h5"
EXPERIMENT_NAME = "plant_disease_classification"

# Extracted from your training history
train_loss = 0.4491          # final epoch training loss
val_loss = 3.3774            # final epoch validation loss
val_accuracy = 0.5278        # final epoch validation accuracy

# Hyperparameters
img_size = 64
batch_size = 32
epochs = 40
learning_rate = 0.001        # Adam default

# -------------------------------
# Load your trained model
# -------------------------------
model = load_model(MODEL_PATH)

# -------------------------------
# Set MLflow experiment
# -------------------------------
mlflow.set_experiment(EXPERIMENT_NAME)

# -------------------------------
# Log to MLflow
# -------------------------------
with mlflow.start_run():
    # Log hyperparameters
    mlflow.log_param("img_size", img_size)
    mlflow.log_param("batch_size", batch_size)
    mlflow.log_param("epochs", epochs)
    mlflow.log_param("learning_rate", learning_rate)

    # Log metrics
    mlflow.log_metric("train_loss", train_loss)
    mlflow.log_metric("val_loss", val_loss)
    mlflow.log_metric("val_accuracy", val_accuracy)

    # Log model
    mlflow.keras.log_model(model, "model")

print("✅ MLflow logging complete! Run `mlflow ui` to view your experiment.")