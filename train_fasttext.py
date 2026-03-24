"""
train_fasttext.py — Train FastText embeddings for Simplified Chinese text

Step 1 of the topic classification pipeline.
"""

import argparse
import pandas as pd
from gensim.models import FastText

# ============================================================
# Step 0: Configure command-line arguments
# ============================================================
parser = argparse.ArgumentParser(description="Trains FastText embeddings on Chinese text")

parser.add_argument(
    "--input",
    nargs="+",
    required=True,
    help="One or more input .tsv files (example: train.tsv dev.tsv test.tsv)"
)
parser.add_argument(
    "--output",
    default="fasttext_model.bin",
    help="Where to save the FastText model (default: fasttext_model.bin)"
)
parser.add_argument(
    "--dim",
    type=int,
    default=100,
    help="Embedding vector size (default: 100)"
)

args = parser.parse_args()

# ============================================================
# Step 1: Load data from all .tsv files
# ============================================================
print("Loading input files...")

all_sentences = []  # list to store all sentences from the input files

for input_file in args.input:
    print(f"  Reading: {input_file}")

    # Load the TSV file with pandas
    # The separator is a tab character (\t), and the columns include: index_id, category, text
    data = pd.read_csv(input_file, sep="\t", header=0)

    # Make sure the 'text' column exists
    if "text" not in data.columns:
        print(f"  ERROR: file {input_file} does not contain the 'text' column")
        exit(1)

    # Add the sentences to the full list
    all_sentences.extend(data["text"].tolist())
    print(f"  -> {len(data)} sentences loaded from {input_file}")

print(f"\nTotal sentences loaded: {len(all_sentences)}")

# ============================================================
# Step 2: Tokenize by splitting each sentence into characters
# ============================================================
# Tokenization decision:
# For Simplified Chinese, we treat EACH CHARACTER as a separate token.
# This works well for Chinese, where each character often carries meaning,
# and also handles Latin letters that may appear in the text.
# We do not use an external word segmentation library (such as jieba)
# in order to keep the code simple and avoid extra dependencies.

print("\nTokenizing sentences (each character = one token)...")

tokenized_sentences = []  # list of lists; each inner list is one sentence split into characters

for sentence in all_sentences:
    # Convert the sentence to string in case it comes in another format
    # and remove extra whitespace
    sentence = str(sentence).strip()

    # Split the sentence into individual characters
    # Example: "今天天气好" -> ["今", "天", "天", "气", "好"]
    characters = list(sentence)

    # Skip empty sentences
    if len(characters) == 0:
        continue

    tokenized_sentences.append(characters)

print(f"Total tokenized sentences: {len(tokenized_sentences)}")

# ============================================================
# Step 3: Train the FastText model with gensim
# ============================================================
print(f"\nTraining FastText model (dim={args.dim})...")
print("This may take a few minutes depending on the size of the data...")

# Create and train the FastText model
# vector_size: size of each word/character vector
# window: how many surrounding tokens to consider as context
# min_count: ignore tokens that appear fewer than this number
# workers: number of threads for faster training
# epochs: how many times the model sees the data
model = FastText(
    sentences=tokenized_sentences,
    vector_size=args.dim,
    window=5,
    min_count=1,
    workers=4,
    epochs=10
)

print("Model trained successfully!")

# ============================================================
# Step 4: Save the model to disk
# ============================================================
print(f"\nSaving model to: {args.output}")

model.save(args.output)

print(f"Model saved to: {args.output}")
print("\n=== train_fasttext.py completed successfully! ===")