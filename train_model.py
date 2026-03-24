"""
train_model.py — Train the PyTorch classifier

Step 3 of the topic classification pipeline.
"""

import argparse
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# ============================================================
# Step 0: Configure command-line arguments
# ============================================================
parser = argparse.ArgumentParser(description="Trains the topic classifier with PyTorch")

parser.add_argument(
    "--embeddings",
    required=True,
    help="Path to the .npy file with training embeddings (example: embeddings_train.npy)"
)
parser.add_argument(
    "--input_tsv",
    required=True,
    help="Path to the training .tsv file (used to read the labels)"
)
parser.add_argument(
    "--model_output",
    default="classifier_model.pt",
    help="Where to save the model weights (default: classifier_model.pt)"
)
parser.add_argument(
    "--epochs",
    type=int,
    default=10,
    help="Number of training epochs (default: 10)"
)
parser.add_argument(
    "--batch_size",
    type=int,
    default=32,
    help="Batch size during training (default: 32)"
)

args = parser.parse_args()

# ============================================================
# Step 1: Load the training embeddings
# ============================================================
print(f"Loading embeddings from: {args.embeddings}")

# Load the NumPy matrix containing the sentence vectors
# Expected shape: (number of sentences, vector dimension)
embeddings = np.load(args.embeddings)

print(f"Embeddings loaded. Shape: {embeddings.shape}")

# ============================================================
# Step 2: Load the labels from the .tsv file
# ============================================================
print(f"\nLoading labels from: {args.input_tsv}")

data = pd.read_csv(args.input_tsv, sep="\t", header=0)
labels_text = data["category"].tolist()

print(f"Total labels loaded: {len(labels_text)}")
print(f"Unique classes found: {sorted(set(labels_text))}")

# ============================================================
# Step 3: Convert text labels to integer numbers
# ============================================================
# Neural networks work with numbers, not text.
# We create a dictionary that maps each label to a unique number:
# Example: {"sports": 0, "science": 1, "politics": 2}

print("\nCreating label-to-number mapping...")

# Get the unique labels in alphabetical order to ensure consistency
unique_classes = sorted(set(labels_text))

# Create the dictionary: label -> integer number
label_map = {label: index for index, label in enumerate(unique_classes)}

print(f"Mapping created: {label_map}")

# Convert the text labels into integer labels
labels_numeric = [label_map[label] for label in labels_text]

# Save the mapping to a JSON file for later use during evaluation
label_map_path = "label_map.json"
with open(label_map_path, "w", encoding="utf-8") as json_file:
    json.dump(label_map, json_file, ensure_ascii=False, indent=2)

print(f"Mapping saved to: {label_map_path}")

# ============================================================
# Step 4: Convert data to PyTorch tensors
# ============================================================
print("\nConverting data to PyTorch tensors...")

# Convert the embeddings (NumPy matrix) to a floating-point tensor
X = torch.tensor(embeddings, dtype=torch.float32)

# Convert the labels (list of integers) to a long integer tensor
y = torch.tensor(labels_numeric, dtype=torch.long)

print(f"Tensors created — X: {X.shape}, y: {y.shape}")

# Check whether a GPU is available and use it if possible
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training device: {device}")

X = X.to(device)
y = y.to(device)

# ============================================================
# Step 5: Create the neural network with torch.nn.Sequential
# ============================================================
# Architecture:
#   - Linear layer: reduce from 'input_size' to 128 neurons
#   - ReLU: activation function (adds non-linearity)
#   - Linear layer: from 128 neurons to 'number of classes'
# The final layer does not use softmax because CrossEntropyLoss
# already applies it internally.

input_size = embeddings.shape[1]      # vector dimension (example: 100)
num_classes = len(unique_classes)     # number of categories

print(f"\nCreating neural network: {input_size} -> 128 -> {num_classes}")

model = nn.Sequential(
    nn.Linear(input_size, 128),   # first linear layer
    nn.ReLU(),                    # activation function
    nn.Linear(128, num_classes)   # output layer (one score per class)
)

# Move the model to the correct device (GPU or CPU)
model = model.to(device)

print("Neural network created successfully!")
print(model)

# ============================================================
# Step 6: Configure the loss function and optimizer
# ============================================================
# CrossEntropyLoss: standard loss function for multi-class classification
# Adam: efficient and widely used optimizer
loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ============================================================
# Step 7: Train the model for multiple epochs
# ============================================================
print(f"\nStarting training for {args.epochs} epoch(s) with batch_size={args.batch_size}...")
print("-" * 50)

num_samples = X.shape[0]  # total number of training sentences

for epoch in range(args.epochs):
    # Shuffle the indices at the beginning of each epoch
    # This helps the model avoid learning the order of the examples
    indices = torch.randperm(num_samples)

    total_epoch_loss = 0.0  # accumulate the loss across batches
    num_batches = 0

    # Iterate through the data in mini-batches
    for start in range(0, num_samples, args.batch_size):
        end = start + args.batch_size

        # Select the indices for the current batch
        batch_indices = indices[start:end]

        # Get the batch data
        X_batch = X[batch_indices]
        y_batch = y[batch_indices]

        # Reset gradients before computing new ones
        optimizer.zero_grad()

        # Pass the data through the model (forward pass)
        output = model(X_batch)

        # Compute the loss between model output and true labels
        loss = loss_function(output, y_batch)

        # Compute gradients (backward pass)
        loss.backward()

        # Update the model weights
        optimizer.step()

        total_epoch_loss += loss.item()
        num_batches += 1

    # Compute the average loss for the epoch
    average_loss = total_epoch_loss / num_batches

    print(f"Epoch {epoch + 1}/{args.epochs} — Average loss: {average_loss:.4f}")

print("-" * 50)
print("Training completed!")

# ============================================================
# Step 8: Save the model weights to disk
# ============================================================
print(f"\nSaving model weights to: {args.model_output}")

# Save only the weights (state_dict), which is the recommended PyTorch practice
torch.save(model.state_dict(), args.model_output)

print(f"Model saved to: {args.model_output}")
print("\n=== train_model.py completed successfully! ===")