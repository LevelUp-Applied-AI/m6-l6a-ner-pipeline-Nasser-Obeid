"""
Module 6 Week A — Lab: NER Pipeline

Build and compare Named Entity Recognition pipelines using spaCy
and Hugging Face on climate-related text data.

Run: python ner_pipeline.py
"""

import unicodedata
import re

import pandas as pd
import numpy as np
import spacy
from transformers import pipeline as hf_pipeline

# Load spaCy model once at module level
nlp = spacy.load("en_core_web_sm")


def load_data(filepath="data/climate_articles.csv"):
    """Load the climate articles dataset.

    Args:
        filepath: Path to the CSV file.

    Returns:
        DataFrame with columns: id, text, source, language, category.
    """
    df = pd.read_csv(filepath)
    print(f"Shape: {df.shape}")
    print(df.head())
    print("\nLanguage distribution:\n", df["language"].value_counts())
    print("\nCategory distribution:\n", df["category"].value_counts())
    word_counts = df["text"].str.split().str.len()
    print(f"\nWord count — mean: {word_counts.mean():.1f}, min: {word_counts.min()}, max: {word_counts.max()}")
    return df


def preprocess_text(text):
    """Preprocess a single text string for NLP analysis.

    Normalize Unicode, lowercase, remove punctuation, tokenize,
    and lemmatize using spaCy.

    Args:
        text: Raw text string.

    Returns:
        List of cleaned, lemmatized token strings.
    """
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    doc = nlp(text)
    return [token.lemma_ for token in doc if not token.is_space]


def extract_spacy_entities(texts):
    """Extract named entities from texts using spaCy NER.

    Args:
        texts: List of (text_id, text_string) tuples.

    Returns:
        DataFrame with columns: text_id, entity_text, entity_label,
        start_char, end_char.
    """
    rows = []
    for text_id, text in texts:
        for ent in nlp(text).ents:
            rows.append((text_id, ent.text, ent.label_, ent.start_char, ent.end_char))
    return pd.DataFrame(rows, columns=["text_id", "entity_text", "entity_label", "start_char", "end_char"])


def extract_hf_entities(texts):
    """Extract named entities from texts using Hugging Face NER.

    Uses the dslim/bert-base-NER model.

    Args:
        texts: List of (text_id, text_string) tuples.

    Returns:
        DataFrame with columns: text_id, entity_text, entity_label,
        start_char, end_char.
    """
    ner = hf_pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")
    rows = []
    for text_id, text in texts:
        for ent in ner(text):
            rows.append((text_id, ent["word"], ent["entity_group"], ent["start"], ent["end"]))
    return pd.DataFrame(rows, columns=["text_id", "entity_text", "entity_label", "start_char", "end_char"])


def compare_ner_outputs(spacy_df, hf_df):
    """Compare entity extraction results from spaCy and Hugging Face.

    Args:
        spacy_df: DataFrame of spaCy entities (from extract_spacy_entities).
        hf_df: DataFrame of HF entities (from extract_hf_entities).

    Returns:
        Dictionary with keys:
          'spacy_counts': dict of entity_label → count for spaCy
          'hf_counts': dict of entity_label → count for HF
          'total_spacy': int total entities from spaCy
          'total_hf': int total entities from HF
    """
    spacy_counts = spacy_df["entity_label"].value_counts().to_dict()
    hf_counts = hf_df["entity_label"].value_counts().to_dict()

    spacy_set = set(zip(spacy_df["text_id"], spacy_df["entity_text"].str.lower()))
    hf_set = set(zip(hf_df["text_id"], hf_df["entity_text"].str.lower()))

    both = spacy_set & hf_set
    only_spacy = spacy_set - hf_set
    only_hf = hf_set - spacy_set

    print(f"spaCy total: {len(spacy_df)} | HF total: {len(hf_df)}")
    print(f"Found by both: {len(both)} | Only spaCy: {len(only_spacy)} | Only HF: {len(only_hf)}")

    return {
        "spacy_counts": spacy_counts,
        "hf_counts": hf_counts,
        "total_spacy": len(spacy_df),
        "total_hf": len(hf_df),
        "both": len(both),
        "only_spacy": len(only_spacy),
        "only_hf": len(only_hf),
    }


def evaluate_ner(predicted_df, gold_df):
    """Evaluate NER predictions against gold-standard annotations.

    Computes entity-level precision, recall, and F1. An entity is a
    true positive if both the entity text and label match a gold entry
    for the same text_id.

    Args:
        predicted_df: DataFrame with columns text_id, entity_text,
                      entity_label.
        gold_df: DataFrame with columns text_id, entity_text,
                 entity_label.

    Returns:
        Dictionary with keys: 'precision', 'recall', 'f1' (floats 0–1).
    """
    gold_set = set(zip(gold_df["text_id"], gold_df["entity_text"].str.lower(), gold_df["entity_label"]))

    # Only evaluate on texts present in gold
    gold_text_ids = gold_df["text_id"].unique()
    pred = predicted_df[predicted_df["text_id"].isin(gold_text_ids)]
    pred_set = set(zip(pred["text_id"], pred["entity_text"].str.lower(), pred["entity_label"]))

    tp = len(pred_set & gold_set)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(gold_set) if gold_set else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


if __name__ == "__main__":
    # Load data
    df = load_data()
    if df is not None:
        print(f"Loaded {len(df)} articles, {df['language'].value_counts().to_dict()}")

        # Filter English texts
        en_df = df[df["language"] == "en"]
        texts = list(zip(en_df["id"], en_df["text"]))
        print(f"Processing {len(texts)} English articles")

        # Preprocess sample
        sample = preprocess_text(en_df["text"].iloc[0])
        if sample is not None:
            print(f"Sample preprocessed tokens: {sample[:10]}")

        # spaCy NER
        spacy_entities = extract_spacy_entities(texts)
        if spacy_entities is not None:
            print(f"\nspaCy entities: {len(spacy_entities)} total")

        # HF NER
        hf_entities = extract_hf_entities(texts)
        if hf_entities is not None:
            print(f"HF entities: {len(hf_entities)} total")

        # Compare
        if spacy_entities is not None and hf_entities is not None:
            comparison = compare_ner_outputs(spacy_entities, hf_entities)
            if comparison is not None:
                print(f"\nComparison: {comparison}")

        # Evaluate against gold standard
        gold = pd.read_csv("data/gold_entities.csv")
        if spacy_entities is not None:
            metrics = evaluate_ner(spacy_entities, gold)
            if metrics is not None:
                print(f"\nspaCy evaluation: {metrics}")