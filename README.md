# Project Overview

A small decoder-only Transformer language model built from scratch in PyTorch.
The model is trained on text from *The Wonderful Wizard of Oz* and generates character-by-character continuations.

## Features

- Character-level tokenization
- Causal self-attention
- Transformer blocks
- Training and validation loss
- Temperature and top-k sampling
- CPU, CUDA, and Apple MPS support

## How It Works

First, the model converts the input text to character IDs. These IDs are then represented by a combination of character embeddings and position embeddings from embedding tables. These representations will then pass through Transformer blocks, which use causal self-attention and a feed-forward network to take earlier characters into account without peeking ahead.

After going through all Transformer blocks, the output layer computes logits, or scores, for every possible next character. If the model is currently training, it will compare its predictions to the correct next characters and generate the loss (error). It will use this loss to adjust the weights used throughout the model to improve pattern-recognition. If the model is generating, it converts logits into probabilities, samples a character, and appends it to the sequence. The model will repeat to further generate text.

<img width="1573" height="1964" alt="CLT-Flowchart" src="https://github.com/user-attachments/assets/57d4a9ea-6983-4bf9-8c09-7d85d1f2fa5f" />

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

From the project folder, run:

```bash
python character_level_transformer.py
```

## Results

The model was trained on *The Wonderful Wizard of Oz* for 3,000 steps using Apple MPS.

### Training Settings

| Setting | Value |
| --- | --- |
| Batch size | 32 |
| Context length | 128 characters |
| Training steps | 3,000 |
| Learning rate | 0.0003 |
| Model width | 256 |
| Attention heads | 8 |
| Transformer layers | 6 |
| Dropout rate | 0.1 |

### Training and Validation Loss

<img width="1659" height="1003" alt="CLT-Loss-Graph" src="https://github.com/user-attachments/assets/c2134d01-1bb0-484e-bda5-660d9a211066" />

There were decreases in both training and validation loss during training. The final recorded losses at step 2,900 were **1.0021** for training and **1.4209** for validation.

The reason for the gap between the two losses is likely due to overfitting. This is when the model becomes increasingly good at predicting the training text, but those improvements don't carry over as much to text it hasn't trained on. However, the validation loss still continued to decrease overall, indicating that its predictions were still improving.

### Generated Text

After training, the model generated the following sample:

```text
Once upon a time, and Zeb proud the seat was because he
opened in the dama-fruit against to the close and much to good around
sis breakfast before he for a start that he people while it could
remainly to feet him appeared. The girl said to him of his pocket and
from his bone head, until so they came to a fight. So,
```

## Experiment: Dropout and Overfitting

In my results above, I noticed a gap between training and validation loss. I wanted to see how increasing the dropout rate would affect this gap.

I trained models with dropout rates of **0.1** and **0.3**, keeping all other settings constant.

<img width="1663" height="1003" alt="CLT-Loss-by-Dropout" src="https://github.com/user-attachments/assets/f8e2639c-8602-4cc6-a3f9-076ac7c96355" />

| Dropout rate | Training loss | Validation loss | Gap |
| --- | ---: | ---: | ---: |
| 0.1 | 1.0021 | 1.4209 | 0.4188 |
| 0.3 | 1.3463 | 1.5291 | 0.1828 |

The higher dropout rate seemed to reduce the gap between training and validation loss, suggesting less overfitting. However, it also resulted in a higher validation loss. The model with 0.1 dropout performed better on the validation text.

Note: This comparison is based on one run per dropout rate, so random variation could have affected the results. To determine consistency among difference, more runs are needed.

## Limitations

This is a small educational model. It learns text patterns and writing style but does not truly understand plot, facts, or reasoning.
