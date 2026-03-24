"""
evaluate.py — Evaluate the trained model

Step 4 of the topic classification pipeline.
"""

import argparse
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, accuracy_score

# ============================================================
# Step 0: Configure command-line arguments
# ============================================================
parser = argparse.ArgumentParser(description="Evaluates the topic classification model")

parser.add_argument(
    "--embeddings",
    required=True,
    help="Path to the .npy file with embeddings to evaluate (example: embeddings_dev.npy)"
)
parser.add_argument(
    "--input_tsv",
    required=True,
    help="Path to the .tsv file with the true labels (example: dev.tsv)"
)
parser.add_argument(
    "--model",
    default="classifier_model.pt",
    help="Path to the saved model (default: classifier_model.pt)"
)
parser.add_argument(
    "--label_map",
    default="label_map.json",
    help="Path to the JSON file with the label mapping (default: label_map.json)"
)

args = parser.parse_args()

# ============================================================
# Step 1: Load the embeddings
# ============================================================
print(f"Loading embeddings from: {args.embeddings}")

embeddings = np.load(args.embeddings)

print(f"Embeddings loaded. Shape: {embeddings.shape}")

# ============================================================
# Step 2: Load the true labels from the .tsv file
# ============================================================
print(f"\nLoading labels from: {args.input_tsv}")

data = pd.read_csv(args.input_tsv, sep="\t", header=0)
true_labels_text = data["category"].tolist()

print(f"Total labels loaded: {len(true_labels_text)}")

# ============================================================
# Step 3: Load the label mapping from label_map.json
# ============================================================
print(f"\nLoading label mapping from: {args.label_map}")

with open(args.label_map, "r", encoding="utf-8") as json_file:
    label_map = json.load(json_file)

# Create the inverse mapping: number -> label
# Example: {0: "sports", 1: "science", 2: "politics"}
inverse_label_map = {index: label for label, index in label_map.items()}

print(f"Label mapping loaded: {label_map}")

# Convert text labels into numbers using the loaded mapping
true_labels_numeric = [label_map[label] for label in true_labels_text]

# ============================================================
# Step 4: Rebuild the same neural network architecture
# ============================================================
# IMPORTANT: The architecture must be EXACTLY the same as in train_model.py
# Otherwise, the saved weights will not match the network structure

input_size = embeddings.shape[1]     # vector dimension (example: 100)
num_classes = len(label_map)         # number of classes

print(f"\nRebuilding neural network: {input_size} -> 128 -> {num_classes}")

model = nn.Sequential(
    nn.Linear(input_size, 128),   # first linear layer
    nn.ReLU(),                    # activation function
    nn.Linear(128, num_classes)   # output layer
)

# ============================================================
# Step 5: Load the saved model weights
# ============================================================
print(f"Loading model weights from: {args.model}")

# Select the device (GPU or CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Load the saved weights into the model
# map_location ensures compatibility between CPU and GPU
model.load_state_dict(torch.load(args.model, map_location=device))

# Move the model to the correct device
model = model.to(device)

# Put the model in evaluation mode
# This disables training-specific behavior such as dropout
model.eval()

print("Model weights loaded successfully!")

# ============================================================
# Step 6: Convert embeddings to tensor and run inference
# ============================================================
print("\nRunning inference...")

# Convert embeddings to a PyTorch tensor
X = torch.tensor(embeddings, dtype=torch.float32).to(device)

# torch.no_grad() disables gradient computation
# We do not need gradients during evaluation, which saves memory and time
with torch.no_grad():
    output = model(X)  # raw scores for each class (logits)

    # Take the index of the class with the highest score for each sentence
    predicted_labels_numeric = torch.argmax(output, dim=1).cpu().numpy()

print(f"Inference completed. Total predictions: {len(predicted_labels_numeric)}")

# Convert numeric predictions back to text labels for display
predicted_labels_text = [inverse_label_map[pred] for pred in predicted_labels_numeric]

# ============================================================
# Step 7: Compute and print evaluation metrics
# ============================================================
print("\n" + "=" * 40)
print("=== Evaluation Results ===")
print("=" * 40)

# --- Accuracy ---
accuracy = accuracy_score(true_labels_text, predicted_labels_text)
print(f"\nAccuracy: {accuracy:.4f}  ({accuracy * 100:.2f}%)")

# --- Confusion Matrix ---
# The confusion matrix shows, for each true class (rows),
# how many times the model predicted each possible class (columns).
# Diagonal cells = correct predictions; off-diagonal cells = errors.

# Get the list of class names in the order defined by the mapping
class_names = [inverse_label_map[i] for i in range(num_classes)]

matrix = confusion_matrix(true_labels_text, predicted_labels_text, labels=class_names)

print("\nConfusion Matrix:")

# Calculate column width for aligned printing
column_width = max(len(name) for name in class_names) + 2

# Print the header row with class names
header = " " * column_width + "".join(f"{name:>{column_width}}" for name in class_names)
print(header)

# Print each row of the matrix with the true class name in front
for i, class_name in enumerate(class_names):
    row_values = "".join(f"{value:>{column_width}}" for value in matrix[i])
    print(f"{class_name:<{column_width}}{row_values}")

print("\n" + "=" * 40)
print("\n=== evaluate.py completed successfully! ===")