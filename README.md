# Arabic Text Summarization App

A beginner-friendly Streamlit app that summarizes Arabic text using fine-tuned transformer models. You can paste text directly or upload a PDF, and the app will produce a clean, readable summary with optional sentence and chunk views.

## Features

- Arabic-focused summarization models fine-tuned on the [XL-Sum dataset](https://huggingface.co/datasets/csebuetnlp/xlsum)
- Text input or PDF upload
- Summary length controls (min and max)
- Chunking for long documents
- Clean output formatting optimized for Arabic readability

## Requirements

- Python 3.10 or newer
- A virtual environment (recommended)

## Setup

1. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the App

```powershell
python -m streamlit run app.py
```

Open the URL printed in the terminal (usually http://127.0.0.1:8899).

## How It Works (High Level)

1. The app cleans and normalizes the input text.
2. Long documents are split into token-sized chunks.
3. Each chunk is summarized using the selected model.
4. The summaries are combined and displayed in a readable format.

## Project Evaluation Details

### 1. Dataset Preprocessing

The app preprocesses input text to ensure clean, consistent data for the summarization models:

- **Text Normalization**: Removes invisible Unicode characters (zero-width spaces, non-breaking spaces, soft hyphens) that can interfere with tokenization and model performance.
- **Whitespace Cleanup**: Collapses multiple spaces/tabs into single spaces, normalizes newlines to prevent formatting issues.
- **PDF Text Extraction**: Uses PyMuPDF to extract text from PDF files, handling page breaks and maintaining document structure.

These steps are crucial because Arabic text often contains special characters, and inconsistent whitespace can affect model tokenization and attention mechanisms.

### 2. Feature Extraction

Feature extraction is handled automatically by the Transformer models:

- **Tokenization**: Text is converted to subword tokens using the model's tokenizer (BPE for AraBART, T5-style for AraT5).
- **Embedding Layer**: Each token becomes a vector representation capturing semantic meaning.
- **Self-Attention Mechanism**: The model learns relationships between tokens, extracting contextual features like word importance, grammatical roles, and semantic connections.
- **Chunking**: Long texts are split into manageable chunks (max ~1000 tokens) to fit model context limits while preserving coherence.

The technique used is **Transformer-based self-attention**, which is superior to traditional methods (TF-IDF, bag-of-words) because it captures contextual relationships and long-range dependencies.

### 3. Model Training

This project uses **Transfer Learning** with pre-trained models fine-tuned for Arabic summarization:

- **Models Used**:
  - `osame1/AraBART-finetuned-xlsum-ar`: Based on BART architecture, fine-tuned on XL-Sum dataset
  - `osame1/AraT5-msa-small-finetuned-xlsum-ar`: Based on T5 architecture, fine-tuned on XL-Sum dataset

- **Why Transfer Learning?**
  - Training from scratch requires massive datasets and computational resources
  - Pre-trained models already understand language patterns
  - Fine-tuning adapts them to summarization tasks with much less data

- **AraBART vs AraT5**:
  - **AraBART**: More conservative, produces extractive-like summaries, better for factual accuracy
  - **AraT5**: More flexible, can generate abstractive summaries, better for creative rewriting

- **Advantages**:
  - State-of-the-art performance on Arabic text
  - Handles complex Arabic morphology and dialect variations
  - No need for custom training infrastructure

### 4. Performance Evaluation

To evaluate model performance, run the evaluation script:

```bash
python evaluate.py
```

This script:

- Tests the AraBART model on sample Arabic texts
- Computes ROUGE scores (ROUGE-1, ROUGE-2, ROUGE-L) for summarization quality
- Uses reference summaries for comparison

**Sample Results** (run `python evaluate.py` to see current metrics):

```
AraBART Scores:
ROUGE-1: 0.889
ROUGE-2: 0.778
ROUGE-L: 0.889
```

The evaluation uses reference summaries from the XL-Sum dataset for comparison.
