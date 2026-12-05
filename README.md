# English-German Transformer Translation System

## Project Overview
An English-to-German Neural Machine Translation system developed using an improved Transformer Encoder-Decoder architecture.

## Models
1. Baseline Transformer
2. Linformer Transformer
3. Gated Feed-Forward Transformer
4. Pre-Layer Normalization Transformer
5. Combined Improved Transformer

## Best Result
The Combined Improved Transformer achieved a BLEU score of 24.4545 on the Multi30k test dataset.

## Technologies
- Python
- PyTorch
- Streamlit
- SentencePiece
- SacreBLEU

## Features
- English-to-German translation
- Comparison of five Transformer architectures
- Performance dashboard
- BLEU score comparison
- Training and validation loss visualizations

## Running Locally

Install dependencies using:

    pip install -r requirements.txt

Run the application using:

    streamlit run app.py

## Research Configuration
- Dataset: Multi30k
- Vocabulary size: 8,000
- Embedding dimension: 256
- Attention heads: 8
- Encoder/Decoder layers: 3
- Training epochs: 10
- Batch size: 64
