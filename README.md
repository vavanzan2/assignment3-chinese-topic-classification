# Simplified Chinese Topic Classification Pipeline

A procedural Python pipeline for topic classification of Simplified Chinese sentences, using FastText embeddings and a PyTorch neural network classifier.

---

## Project Structure

```
pipeline.py           ← main script: runs everything in order
train_fasttext.py     ← trains FastText embeddings
embed_sentences.py    ← converts sentences into numerical vectors
train_model.py        ← trains the PyTorch classifier
evaluate.py           ← evaluates the model and prints results
train.tsv             ← training data
dev.tsv               ← validation data
test.tsv              ← test data
README.md             ← this documentation
```

---

## 1. Installing Dependencies

```bash
pip install pandas gensim torch numpy scikit-learn
```

> **Note for university servers (mltgpu / mltgpu-2):**  
> If using GPU, make sure PyTorch is installed with CUDA support:
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cu118
> ```

---

## 2. Running Each Script Individually

### `train_fasttext.py` — Train embeddings

Trains a FastText model using sentences from all three splits:

```bash
python train_fasttext.py --input train.tsv dev.tsv test.tsv --output fasttext_model.bin --dim 100
```

**Output:** `fasttext_model.bin`

---

### `embed_sentences.py` — Generate sentence vectors

Run once for each split:

```bash
python embed_sentences.py --model fasttext_model.bin --input train.tsv --output_embeddings embeddings_train.npy
python embed_sentences.py --model fasttext_model.bin --input dev.tsv   --output_embeddings embeddings_dev.npy
python embed_sentences.py --model fasttext_model.bin --input test.tsv  --output_embeddings embeddings_test.npy
```

**Output:** `.npy` files containing one vector per sentence.

---

### `train_model.py` — Train the classifier

```bash
python train_model.py \
    --embeddings embeddings_train.npy \
    --input_tsv train.tsv \
    --model_output classifier_model.pt \
    --epochs 10 \
    --batch_size 32
```

**Output:** `classifier_model.pt`, `label_map.json`, per-epoch loss log.

---

### `evaluate.py` — Evaluate the model

```bash
# On the validation split
python evaluate.py \
    --embeddings embeddings_dev.npy \
    --input_tsv dev.tsv \
    --model classifier_model.pt \
    --label_map label_map.json

# On the test split
python evaluate.py \
    --embeddings embeddings_test.npy \
    --input_tsv test.tsv \
    --model classifier_model.pt \
    --label_map label_map.json
```

**Output:** accuracy and confusion matrix printed to the terminal.

---

## 3. Running the Full Pipeline

The `pipeline.py` script runs all steps automatically in the correct order:

```bash
python pipeline.py --train train.tsv --dev dev.tsv --test test.tsv --epochs 10 --dim 100
```

If any step fails, the pipeline stops and displays the error.

---

## 4. Tokenization Decision

For Simplified Chinese, each **character** is treated as an individual token.  
An example is: `"今天天气好"` → `["今", "天", "天", "气", "好"]`

I used character-level tokenization because it is the simplest option for this assignment. It also works well with FastText, since FastText can still learn from small character patterns.

---

## 5. Interpreting the Confusion Matrix

The confusion matrix helps show how the predicted labels compare to the real labels.

The model predicted **science/technology** and **politics** much more often than the other classes. This means it learned something from the data, but it still had a hard time telling all the topics apart.

For example, in the test set, sentences from classes like **entertainment**, **geography**, **health**, and **travel** were often predicted as **science/technology**. So even when the true label was different, the model kept choosing the same class many times.

How to read the confusion matrix:

- the **main diagonal** shows the correct predictions
- the values outside the diagonal are mistakes
- if one column has many values, it means the model is predicting that class too often

From this matrix, we can see that the classifier is still weak and does not separate the seven topics very well.
---

## 6. Is the Model Above Chance?

The dataset has **7 classes**:

- entertainment
- geography
- health
- politics
- science/technology
- sports
- travel

A random classifier with 7 classes would achieve about **1/7 ≈ 14.3%** accuracy by chance.

In the 10-epoch experiment, results were:

- **Train accuracy:** 28.25%
- **Dev accuracy:** 29.29%
- **Test accuracy:** 25.00%

The model is above chance, because random guessing would give around 14.3% accuracy, and the results were higher than that.

However, the performance is still not very good. Looking at the confusion matrices, we can see that the model predicts some classes much more than others, especially **science/technology** and **politics**. So it is still having trouble separating the topics properly.

The pipeline itself worked on mltgpu and created all the expected files. From these results, The code is working, but the classifier is still weak and confuses several classes.

---

## 7.  Example Terminal Session on mltgpu

```bash
$ ssh -p 62266 -L8239:localhost:8239 xvanzv@mltgpu.flov.gu.se
xvanzv@mltgpu.flov.gu.se's password:
----------------------------------------
Welcome to the host mltgpu.flov.gu.se
Fedora 40 (Server Edition)
----------------------------------------

xvanzv@GU.GU.SE@mltgpu:~$ cd ~/Assignment3
xvanzv@GU.GU.SE@mltgpu:~/Assignment3$ pip install -r requirements.txt
Defaulting to user installation because normal site-packages is not writeable
Requirement already satisfied: pandas ...
Requirement already satisfied: gensim ...
Requirement already satisfied: torch ...
Requirement already satisfied: numpy ...
Requirement already satisfied: scikit-learn ...

xvanzv@GU.GU.SE@mltgpu:~/Assignment3$ python -c "import torch; print(torch.cuda.is_available())"
True

xvanzv@GU.GU.SE@mltgpu:~/Assignment3$ python -c "import torch; print(torch.cuda.get_device_name(0))"
NVIDIA GeForce GTX 1080 Ti

xvanzv@GU.GU.SE@mltgpu:~/Assignment3$ head -n 3 train.tsv
index_id	category	text
431	geography	土耳其三面环海：西面是爱琴海，北面是黑海，南面则是地中海。
403	science/technology	在战争开始时，它们大多在海面上航行，但随着雷达的发展和精确度的提高，潜艇被迫潜入水下以免被发现。

xvanzv@GU.GU.SE@mltgpu:~/Assignment3$ python pipeline.py --train train.tsv --dev dev.tsv --test test.tsv --epochs 10 --dim 100

[STEP 1] Starting: Train FastText embeddings
...
[STEP 1] Completed: Train FastText embeddings

[STEP 2] Starting: Generate embeddings for the training split
...
[STEP 2] Completed: Generate embeddings for the training split

[STEP 3] Starting: Generate embeddings for the validation split (dev)
...
[STEP 3] Completed: Generate embeddings for the validation split (dev)

[STEP 4] Starting: Generate embeddings for the test split
...
[STEP 4] Completed: Generate embeddings for the test split

[STEP 5] Starting: Train the PyTorch classifier
Training device: cuda
Epoch 1/10 — Average loss: 1.8955
Epoch 2/10 — Average loss: 1.8272
Epoch 3/10 — Average loss: 1.7987
Epoch 4/10 — Average loss: 1.7878
Epoch 5/10 — Average loss: 1.7821
Epoch 6/10 — Average loss: 1.7793
Epoch 7/10 — Average loss: 1.7765
Epoch 8/10 — Average loss: 1.7741
Epoch 9/10 — Average loss: 1.7741
Epoch 10/10 — Average loss: 1.7724
[STEP 5] Completed: Train the PyTorch classifier

[STEP 6] Starting: Evaluate on the training split
Accuracy: 0.2825  (28.25%)
[STEP 6] Completed: Evaluate on the training split

[STEP 7] Starting: Evaluate on the validation split (dev)
Accuracy: 0.2929  (29.29%)
[STEP 7] Completed: Evaluate on the validation split (dev)

[STEP 8] Starting: Evaluate on the test split
Accuracy: 0.2500  (25.00%)
[STEP 8] Completed: Evaluate on the test split

============================================================
PIPELINE COMPLETED SUCCESSFULLY!
============================================================
```
