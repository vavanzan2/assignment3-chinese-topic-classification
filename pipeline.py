"""
pipeline.py — Main script that runs all steps in order

Single entry point to run the full pipeline from the terminal.
Calls each script using subprocess and stops if any step fails.
"""

import argparse
import subprocess
import sys

# ============================================================
# Step 0: Configure command-line arguments
# ============================================================
parser = argparse.ArgumentParser(
    description="Runs the full topic classification pipeline in order"
)

parser.add_argument(
    "--train",
    default="train.tsv",
    help="Path to the training file (default: train.tsv)"
)
parser.add_argument(
    "--dev",
    default="dev.tsv",
    help="Path to the validation file (default: dev.tsv)"
)
parser.add_argument(
    "--test",
    default="test.tsv",
    help="Path to the test file (default: test.tsv)"
)
parser.add_argument(
    "--dim",
    type=int,
    default=100,
    help="FastText embedding dimension (default: 100)"
)
parser.add_argument(
    "--epochs",
    type=int,
    default=10,
    help="Number of training epochs for the classifier (default: 10)"
)

args = parser.parse_args()

# ============================================================
# Helper function: run a command and check whether it worked
# ============================================================
def run_step(step_number, description, command):
    """
    Run a terminal command and stop if it fails.

    step_number: step number (example: 1)
    description: short text explaining what the step does
    command: list of strings with the command to execute
    """
    print(f"\n[STEP {step_number}] Starting: {description}")
    print(f"  Command: {' '.join(command)}")
    print("-" * 60)

    # subprocess.run executes the command in the terminal
    # sys.executable ensures we use the same Python running this script
    result = subprocess.run(command)

    print("-" * 60)

    # If the exit code is different from 0, the script failed
    if result.returncode != 0:
        print(f"\n[STEP {step_number}] ERROR! The step failed with exit code: {result.returncode}")
        print("The pipeline was interrupted. Please check the error above.")
        sys.exit(1)

    print(f"[STEP {step_number}] Completed: {description}")

# ============================================================
# Step 1: Train FastText embeddings
# ============================================================
# Use all three files (train, dev, test) to train richer embeddings,
# since FastText is unsupervised and can use all available text.
run_step(
    1,
    "Train FastText embeddings",
    [
        sys.executable, "train_fasttext.py",
        "--input", args.train, args.dev, args.test,
        "--output", "fasttext_model.bin",
        "--dim", str(args.dim)
    ]
)

# ============================================================
# Step 2: Generate embeddings for the training split
# ============================================================
run_step(
    2,
    "Generate embeddings for the training split",
    [
        sys.executable, "embed_sentences.py",
        "--model", "fasttext_model.bin",
        "--input", args.train,
        "--output_embeddings", "embeddings_train.npy"
    ]
)

# ============================================================
# Step 3: Generate embeddings for the validation split (dev)
# ============================================================
run_step(
    3,
    "Generate embeddings for the validation split (dev)",
    [
        sys.executable, "embed_sentences.py",
        "--model", "fasttext_model.bin",
        "--input", args.dev,
        "--output_embeddings", "embeddings_dev.npy"
    ]
)

# ============================================================
# Step 4: Generate embeddings for the test split
# ============================================================
run_step(
    4,
    "Generate embeddings for the test split",
    [
        sys.executable, "embed_sentences.py",
        "--model", "fasttext_model.bin",
        "--input", args.test,
        "--output_embeddings", "embeddings_test.npy"
    ]
)

# ============================================================
# Step 5: Train the PyTorch classifier
# ============================================================
run_step(
    5,
    "Train the PyTorch classifier",
    [
        sys.executable, "train_model.py",
        "--embeddings", "embeddings_train.npy",
        "--input_tsv", args.train,
        "--model_output", "classifier_model.pt",
        "--epochs", str(args.epochs),
        "--batch_size", "32"
    ]
)

# ============================================================
# Step 6: Evaluate on the training split
# ============================================================
run_step(
    6,
    "Evaluate on the training split",
    [
        sys.executable, "evaluate.py",
        "--embeddings", "embeddings_train.npy",
        "--input_tsv", args.train,
        "--model", "classifier_model.pt",
        "--label_map", "label_map.json"
    ]
)

# ============================================================
# Step 7: Evaluate on the validation split (dev)
# ============================================================
run_step(
    7,
    "Evaluate on the validation split (dev)",
    [
        sys.executable, "evaluate.py",
        "--embeddings", "embeddings_dev.npy",
        "--input_tsv", args.dev,
        "--model", "classifier_model.pt",
        "--label_map", "label_map.json"
    ]
)

# ============================================================
# Step 8: Evaluate on the test split
# ============================================================
run_step(
    8,
    "Evaluate on the test split",
    [
        sys.executable, "evaluate.py",
        "--embeddings", "embeddings_test.npy",
        "--input_tsv", args.test,
        "--model", "classifier_model.pt",
        "--label_map", "label_map.json"
    ]
)

# ============================================================
# Pipeline completed!
# ============================================================
print("\n" + "=" * 60)
print("PIPELINE COMPLETED SUCCESSFULLY!")
print("=" * 60)
print("\nGenerated files:")
print("  - fasttext_model.bin    (trained embeddings)")
print("  - embeddings_train.npy  (vectors for the training split)")
print("  - embeddings_dev.npy    (vectors for the validation split)")
print("  - embeddings_test.npy   (vectors for the test split)")
print("  - classifier_model.pt   (classifier weights)")
print("  - label_map.json        (label mapping)")