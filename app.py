import os
from collections.abc import Iterable
import re
from typing import Any, cast

# Force protobuf to use the pure-Python implementation and disable TensorFlow
# at import time so transformers uses PyTorch only.
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("USE_TF", "0")

import fitz
import streamlit as st
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

# --- Streamlit page setup ---
st.set_page_config(
    page_title='Arabic Text Summarization App', layout="wide")
st.title('Arabic Text Summarization App')

# Simple CSS to make the output easy to read for Arabic text.
st.markdown(
    """
<style>
.summary-box {
    background: #f7f5f0;
    border: 1px solid #e2ded3;
    border-radius: 12px;
    padding: 18px 20px;
    line-height: 1.8;
    font-size: 1.05rem;
    direction: rtl;
    color: #000;
}
.summary-meta {
    color: #6b6b6b;
    font-size: 0.9rem;
}
</style>
""",
    unsafe_allow_html=True,
)

# Main input area for raw text.
txt_input = st.text_area('Enter your text', '', height=200)

# Optional PDF upload input.
uploaded_file = st.file_uploader("Or upload a PDF file", type=['pdf'])

# Sidebar: choose between the two Arabic summarization models.
model_choice = cast(
    str,
    st.sidebar.selectbox(
        "Choose a summarization model",
        ("osame1/AraBART-finetuned-xlsum-ar",
         "osame1/AraT5-msa-small-finetuned-xlsum-ar")
    ),
)

# Sidebar: summary length sliders (token-based).
min_length = st.sidebar.slider(
    "Minimum Length of Summary", 10, 100, 30, step=10)
max_length = st.sidebar.slider(
    "Maximum Length of Summary", 50, 300, 130, step=10)

# Load and cache the chosen model so we do it once per session.


@st.cache_resource
def load_model(model_name: str) -> Any:
    """Load and cache a summarization pipeline for the selected model."""
    try:
        from transformers import pipeline

        summarizer = pipeline("summarization", model=model_name, framework="pt")
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load summarization model '{model_name}': {exc}"
        ) from exc
    return cast(Any, summarizer)


def get_tokenizer(summarizer: Any) -> PreTrainedTokenizerBase:
    """Return the tokenizer used by the summarizer (needed for chunking)."""
    # The tokenizer is used for chunking and length checks.
    tokenizer = summarizer.tokenizer
    if tokenizer is None:
        raise RuntimeError("Summarization model tokenizer is unavailable.")
    return tokenizer


def generate_chunks(inp_str: str, summarizer: Any) -> list[str]:
    """Split long input into token-sized chunks safe for the model.
    
    Feature Extraction: This function handles tokenization and chunking.
    - Tokenization converts text to subword tokens that the model can understand
    - Chunking splits long texts to fit the model's context window (~1024 tokens)
    - Each chunk preserves semantic coherence while staying within model limits
    
    The model's tokenizer uses BPE (Byte Pair Encoding) for AraBART or T5-style
    tokenization for AraT5, converting text into numerical token IDs that capture
    semantic meaning and morphological patterns in Arabic.
    """
    # Split long input into safe-sized chunks to avoid model context limits.
    text = inp_str.strip()
    if text == "":
        return []

    tokenizer = get_tokenizer(summarizer)
    model_max_length = getattr(tokenizer, "model_max_length", None)
    config_max_positions = getattr(
        summarizer.model.config, "max_position_embeddings", None)

    # Resolve a practical encoder token limit across model/tokenizer families.
    if isinstance(model_max_length, int) and 0 < model_max_length <= 100000:
        resolved_max_length = model_max_length
    elif isinstance(config_max_positions, int) and config_max_positions > 0:
        resolved_max_length = config_max_positions
    else:
        resolved_max_length = 1024

    # Keep headroom for special tokens/position offsets used by encoder-decoder models.
    max_chunk_tokens = max(128, resolved_max_length - 32)

    input_ids = tokenizer.encode(text, add_special_tokens=False)

    chunks = []
    for start in range(0, len(input_ids), max_chunk_tokens):
        chunk_ids = input_ids[start:start + max_chunk_tokens]
        chunk_text = tokenizer.decode(
            chunk_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        ).strip()
        if chunk_text:
            chunks.append(chunk_text)

    return chunks


# Initialize the summarizer early so failures show clearly in the UI.
try:
    summarizer = load_model(model_choice)
except RuntimeError as exc:
    st.error(str(exc))
    st.stop()


def get_page_text(page: fitz.Page) -> str:
    """Extract text from a PDF page using the best available API."""
    # PyMuPDF supports both get_text and the older getText API.
    getter = getattr(page, "get_text", None) or getattr(page, "getText", None)
    if getter is None:
        raise RuntimeError(
            "PyMuPDF Page object does not support text extraction.")
    return getter()


def extract_text_from_pdf(uploaded_file) -> str:
    """Read a PDF upload and return normalized text from all pages."""
    # Extract text from each page and keep page separation.
    data = uploaded_file.getvalue()
    with fitz.open(stream=data, filetype="pdf") as doc:
        text_parts: list[str] = []
        for page in doc:
            text_parts.append(get_page_text(page))
    return normalize_input_text("\n\n".join(text_parts))


def normalize_input_text(text: str) -> str:
    """Clean common PDF artifacts and normalize whitespace.
    
    Dataset Preprocessing: This function removes invisible Unicode characters
    that can interfere with tokenization and model performance. Arabic text
    often contains zero-width spaces and non-breaking spaces from PDFs.
    Whitespace normalization ensures consistent token boundaries.
    """
    # Normalize whitespace and remove common PDF artifacts.
    if text == "":
        return ""
    cleaned = (
        text.replace("\u00a0", " ")  # Non-breaking space (common in PDFs)
        .replace("\u202f", " ")      # Narrow non-breaking space
        .replace("\u200f", " ")      # Right-to-left mark (RTL control)
        .replace("\u200e", " ")      # Left-to-right mark (LTR control)
        .replace("\u00ad", "")       # Soft hyphen (word break)
    )
    cleaned = re.sub(r"[ \t]+", " ", cleaned)  # Multiple spaces/tabs → single space
    cleaned = re.sub(r"[ \t]*\n[ \t]*", "\n", cleaned)  # Clean newlines
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)  # Max 2 consecutive newlines
    return cleaned.strip()


def summarize_text(text: str, summarizer: Any) -> str:
    """Summarize a chunk of text and return a cleaned summary string."""
    # Run the summarizer with safe defaults and deterministic decoding.
    if text.strip() == "":
        return "Please enter text to summarize."
    min_len, max_len = get_summary_length_bounds(text, summarizer)
    generation_kwargs = get_generation_kwargs(min_len, max_len)
    try:
        raw: object = summarizer(text, **generation_kwargs)
    except ValueError:
        # Some models are sensitive to lengths; fall back to safer settings.
        fallback_kwargs = get_fallback_generation_kwargs(min_len, max_len)
        raw = summarizer(text, **fallback_kwargs)
    if isinstance(raw, dict):
        results = [raw]
    elif isinstance(raw, Iterable):
        results = list(raw)
    else:
        raise RuntimeError(
            "Unexpected output from the summarization pipeline.")

    if not results:
        raise RuntimeError("Summarization pipeline returned no results.")

    first = results[0]
    if not isinstance(first, dict) or "summary_text" not in first:
        raise RuntimeError("Summarization output is missing 'summary_text'.")

    summary_text = first["summary_text"]
    normalized = normalize_whitespace(
        summary_text if isinstance(summary_text, str) else str(summary_text)
    )
    return enforce_summary_max_length(normalized, summarizer, max_len)


def normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace into a single-space string."""
    # Collapse repeated whitespace into a clean single-spaced string.
    return re.sub(r"\s+", " ", text).strip()


def get_generation_kwargs(min_len: int, max_len: int) -> dict[str, Any]:
    """Return the primary generation settings for the model."""
    # Primary generation settings: deterministic, reduced repetition.
    return {
        "max_length": max_len,
        "min_length": min_len,
        "do_sample": False,
        "no_repeat_ngram_size": 3,
        "repetition_penalty": 1.1,
        "truncation": False,
    }


def get_fallback_generation_kwargs(
    min_len: int,
    max_len: int,
) -> dict[str, Any]:
    """Return safer settings if the model rejects the primary ones."""
    # Fallback settings for models that reject the primary parameters.
    return {
        "max_length": max_len,
        "min_length": min_len,
        "do_sample": False,
        "no_repeat_ngram_size": 2,
        "repetition_penalty": 1.05,
        "truncation": True,
    }


def get_summary_length_bounds(
    text: str,
    summarizer: Any,
) -> tuple[int, int]:
    """Clamp user slider lengths to the current input size."""
    # Keep user slider values but never exceed input length.
    min_len, max_len = resolve_summary_lengths(min_length, max_length)
    tokenizer = get_tokenizer(summarizer)
    input_tokens = len(tokenizer.encode(text, add_special_tokens=False))
    if input_tokens > 0:
        max_len = min(max_len, input_tokens)
        min_len = min(min_len, max_len)
    return min_len, max_len


def enforce_summary_max_length(
    summary_text: str,
    summarizer: Any,
    max_len: int,
) -> str:
    """Trim the summary to the maximum token length if needed."""
    # Ensure the final summary is never longer than max_len tokens.
    if max_len <= 0:
        return summary_text
    tokenizer = get_tokenizer(summarizer)
    summary_tokens = tokenizer.encode(summary_text, add_special_tokens=False)
    if len(summary_tokens) <= max_len:
        return summary_text
    trimmed = tokenizer.decode(
        summary_tokens[:max_len],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )
    return normalize_whitespace(trimmed)


def split_sentences(text: str) -> list[str]:
    """Split text into sentences using simple Arabic/English punctuation."""
    # Simple Arabic/English sentence splitter for the bullets view.
    if not text.strip():
        return []
    parts = re.split(r"(?<=[\.\!\?؟؛])\s+", text.strip())
    return [part.strip() for part in parts if part.strip()]


def resolve_summary_lengths(min_len: int, max_len: int) -> tuple[int, int]:
    """Ensure min and max lengths are valid and ordered."""
    # Ensure valid length bounds even if sliders are set inconsistently.
    if min_len > max_len:
        return max_len, min_len
    return min_len, max_len


# --- Main UI action ---
button = st.button('Summarize')
with st.spinner("Generating Summary.."):
    if button:
        # Use text input unless a PDF is provided.
        input_text = normalize_input_text(txt_input)
        if uploaded_file is not None:
            input_text = extract_text_from_pdf(uploaded_file)
        # Break the text into chunks and summarize each chunk.
        chunks = generate_chunks(input_text, summarizer)
        if not chunks:
            st.warning("Please enter text or upload a PDF file.")
            st.stop()
        summary = []
        for chunk in chunks:
            summary.append(summarize_text(chunk, summarizer))
        combined_summary = normalize_whitespace(' '.join(summary))
        # Display the final summary plus optional structured views.
        st.markdown("### Summary")
        st.markdown(
            f"<div class='summary-box'>{combined_summary}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='summary-meta'>Chunks summarized: {len(summary)}</div>",
            unsafe_allow_html=True,
        )
        with st.expander("Summary sentences"):
            sentences = split_sentences(combined_summary)
            if sentences:
                st.markdown(
                    "\n".join(f"- {sentence}" for sentence in sentences))
            else:
                st.write(combined_summary)
        with st.expander("Chunk summaries"):
            for idx, chunk_summary in enumerate(summary, start=1):
                st.markdown(f"**{idx}.** {chunk_summary}")
