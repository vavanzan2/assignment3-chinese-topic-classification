"""
embed_sentences.py — Convert sentences into vectors using FastText

Step 2 of the topic classification pipeline.
Run once for each split: train, dev, and test.
"""

import argparse
import numpy as np
import pandas as pd
from gensim.models import FastText

# ============================================================
# Step 0: Configure command-line arguments
# ============================================================
parser = argparse.ArgumentParser(description="Generates sentence embeddings using FastText")

parser.add_argument(
    "--model",
    default="fasttext_model.bin",
    help="Path to the saved FastText model (default: fasttext_model.bin)"
)
parser.add_argument(
    "--input",
    required=True,
    help="Input .tsv file to process (example: train.tsv)"
)
parser.add_argument(
    "--output_embeddings",
    required=True,
    help="Where to save the vectors in .npy format (example: embeddings_train.npy)"
)

args = parser.parse_args()

# ============================================================
# Step 1: Load the FastText model from disk
# ============================================================
print(f"Loading FastText model from: {args.model}")

# Load the model that was previously saved by train_fasttext.py
model = FastText.load(args.model)

print("Model loaded successfully!")

# ============================================================
# Step 2: Load the .tsv file with the sentences
# ============================================================
print(f"\nLoading input file: {args.input}")

# The file has tab-separated columns such as index_id, category, and text
data = pd.read_csv(args.input, sep="\t", header=0)

# Extract only the sentence column (labels are not used here)
sentences = data["text"].tolist()

print(f"Total number of sentences loaded: {len(sentences)}")

# ============================================================
# Step 3: Generate one vector for each sentence by averaging character vectors
# ============================================================
# For each sentence:
#   1. Split the sentence into individual characters
#   2. Get the numeric vector of each character from the FastText model
#   3. Compute the average of all vectors -> this becomes the sentence vector
# This is a simple strategy called "mean pooling".

print("\nGenerating sentence embeddings (average of character vectors)...")

vector_size = model.vector_size  # vector dimension (for example: 100)
embeddings = []  # this will store one vector per sentence

for i, sentence in enumerate(sentences):
    sentence = str(sentence).strip()

    # Split the sentence into characters
    # Example: "今天天气好" -> ["今", "天", "天", "气", "好"]
    characters = list(sentence)

    if len(characters) == 0:
        # If the sentence is empty, use a zero vector
        sentence_vector = np.zeros(vector_size)
    else:
        # Get the vector for each character
        # FastText can generate vectors even for unseen characters
        character_vectors = []
        for character in characters:
            vector = model.wv[character]  # numeric vector of the character
            character_vectors.append(vector)

        # Convert the list of vectors into a NumPy matrix and compute the mean
        # Result: one single vector representing the entire sentence
        matrix = np.array(character_vectors)
        sentence_vector = np.mean(matrix, axis=0)

    embeddings.append(sentence_vector)

    # Show progress every 1000 sentences
    if (i + 1) % 1000 == 0:
        print(f"  Processed {i + 1}/{len(sentences)} sentences...")

# Convert the list of vectors into the final NumPy matrix
# Matrix shape: (number of sentences, vector dimension)
embeddings = np.array(embeddings)

print(f"\nEmbeddings generated! Matrix shape: {embeddings.shape}")

# ============================================================
# Step 4: Save the embeddings to a .npy file
# ============================================================
# The .npy format is specific to NumPy and is efficient for saving numeric matrices
# The labels are NOT saved here — they remain in the original .tsv file

print(f"\nSaving embeddings to: {args.output_embeddings}")

np.save(args.output_embeddings, embeddings)

print(f"Embeddings saved to: {args.output_embeddings}")
print("\n=== embed_sentences.py completed successfully! ===")