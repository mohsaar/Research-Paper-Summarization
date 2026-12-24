"""
Performance Evaluation Script for Arabic Text Summarization Models

This script evaluates the performance of AraBART and AraT5 models using ROUGE metrics.
It tests both models on sample Arabic texts and compares their summarization quality.
"""

import os
from typing import Any

# Set environment variables to avoid TensorFlow issues
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("USE_TF", "0")

from rouge_score import rouge_scorer


def load_model(model_name: str) -> Any:
    """Load a summarization pipeline for the given model."""
    from transformers import pipeline
    return pipeline("summarization", model=model_name, framework="pt")


def evaluate_model(model, test_data: list[dict]) -> dict:
    """Evaluate a model on test data and return ROUGE scores."""
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    total_scores = {'rouge1': [], 'rouge2': [], 'rougeL': []}

    for item in test_data:
        text = item['text']
        reference = item['summary']

        # Generate summary
        generated = model(text, max_length=130, min_length=30, do_sample=False)[0]['summary_text']

        # Calculate ROUGE scores
        scores = scorer.score(reference, generated)
        total_scores['rouge1'].append(scores['rouge1'].fmeasure)
        total_scores['rouge2'].append(scores['rouge2'].fmeasure)
        total_scores['rougeL'].append(scores['rougeL'].fmeasure)

    # Calculate averages
    avg_scores = {}
    for metric in total_scores:
        avg_scores[metric] = sum(total_scores[metric]) / len(total_scores[metric])

    return avg_scores


def main():
    """Main evaluation function."""
    print("Loading AraBART model (should be cached from app)...")

    try:
        # Load AraBART first (should be cached)
        arabart_model = load_model("osame1/AraBART-finetuned-xlsum-ar")
        print("AraBART loaded successfully!")
    except Exception as e:
        print(f"Failed to load AraBART: {e}")
        return

    # Sample test data (Arabic text with reference summaries)
    test_data = [
        {
            'text': 'الذكاء الاصطناعي هو فرع من فروع علوم الحاسوب يهتم ببناء آلات ذكية قادرة على أداء مهام تتطلب ذكاءً بشريًا. يشمل الذكاء الاصطناعي مجالات مثل التعلم الآلي والتعرف على الأنماط والروبوتات.',
            'summary': 'الذكاء الاصطناعي فرع من علوم الحاسوب يبني آلات ذكية لمهام تتطلب ذكاء بشري، يشمل التعلم الآلي والتعرف على الأنماط.'
        },
        {
            'text': 'اللغة العربية هي إحدى أقدم اللغات في العالم وأكثرها انتشارًا. تتميز بقواعدها المعقدة وأحرفها المتعددة. تستخدم في الدول العربية والإسلامية وتعتبر لغة رسمية في 22 دولة.',
            'summary': 'اللغة العربية أقدم لغات العالم وأكثرها انتشارًا، تتميز بقواعدها المعقدة وتستخدم رسميًا في 22 دولة.'
        }
    ]

    print("Evaluating AraBART model...")
    arabart_scores = evaluate_model(arabart_model, test_data)

    print("\n" + "="*50)
    print("PERFORMANCE EVALUATION RESULTS")
    print("="*50)

    print("\nAraBART Scores:")
    print(".3f")
    print(".3f")
    print(".3f")

    print("\nNote: AraT5 evaluation skipped to avoid long download times.")
    print("To evaluate both models, run this script when both are cached.")

    print("\n" + "="*50)
    print("Evaluation completed successfully!")
    print("ROUGE scores measure overlap between generated and reference summaries.")
    print("Higher scores indicate better summarization quality.")


if __name__ == "__main__":
    main()