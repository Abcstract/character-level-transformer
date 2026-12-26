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

<img width="1995" height="2500" alt="CLT-Flowchart" src="https://github.com/user-attachments/assets/bd3b7085-1d30-43e0-9263-3100839b0127" />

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

## Experiment

## Limitations

This is a small educational model. It learns text patterns and writing style but does not truly understand plot, facts, or reasoning.
