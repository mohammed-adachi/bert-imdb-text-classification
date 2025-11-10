# BERT IMDB Text Classification

This project fine-tunes a pre-trained BERT model (`bert-base-cased`) for sentiment analysis on the IMDB movie reviews dataset.

## Project Description

The notebook `train_bert_imdb.ipynb` performs the following steps:

1. Load the IMDB dataset using the `datasets` library.
2. Tokenize the text using `AutoTokenizer`.
3. Fine-tune `bert-base-cased` model for sequence classification.
4. Train and evaluate the model using Hugging Face `Trainer`.

## Requirements

- Python 3.8+
- PyTorch
- Hugging Face Transformers
- Datasets

Install the dependencies using:

```bash
pip install -r requirements.txt
