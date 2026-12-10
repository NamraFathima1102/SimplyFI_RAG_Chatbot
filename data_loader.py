"""Dataset loading, cleaning, and document preparation utilities."""

from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_TEXT_COLUMNS = ("question", "answer")


def clean_faq_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean a raw FAQ DataFrame by handling missing values and duplicates.

    Args:
        df: Raw DataFrame loaded from the college FAQ CSV file.

    Returns:
        A tuple containing:
            - Cleaned DataFrame with normalized text and reset index.
            - Dictionary summarizing cleaning statistics.
    """
    raw_rows = len(df)
    cleaned = df.copy()

    expected_cols = ["faq_id", "category", "question", "answer", "contact_office"]
    for col in expected_cols:
        if col not in cleaned.columns:
            cleaned[col] = pd.NA

    # Normalize whitespace and treat blank strings as missing values.
    for col in expected_cols:
        cleaned[col] = cleaned[col].astype("string").str.strip()
        cleaned.loc[cleaned[col] == "", col] = pd.NA

    # Drop records missing essential question or answer text.
    before_missing_drop = len(cleaned)
    cleaned = cleaned.dropna(subset=list(REQUIRED_TEXT_COLUMNS)).copy()
    dropped_missing = before_missing_drop - len(cleaned)

    # Fill missing optional metadata with sensible defaults.
    cleaned["category"] = cleaned["category"].fillna("General")
    cleaned["contact_office"] = cleaned["contact_office"].fillna("General Administration")

    # Deduplicate using case-insensitive normalized question text.
    cleaned["_question_norm"] = cleaned["question"].str.lower().str.replace(r"\s+", " ", regex=True)
    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["_question_norm"], keep="first").copy()
    dropped_duplicates = before_dedup - len(cleaned)
    cleaned = cleaned.drop(columns=["_question_norm"]).reset_index(drop=True)

    # Backfill any missing FAQ IDs after cleaning.
    missing_ids = cleaned["faq_id"].isna()
    if missing_ids.any():
        for idx in cleaned.index[missing_ids]:
            cleaned.at[idx, "faq_id"] = f"FAQ-AUTO-{idx + 1:03d}"

    stats = {
        "raw_rows": raw_rows,
        "dropped_missing": dropped_missing,
        "dropped_duplicates": dropped_duplicates,
        "clean_rows": len(cleaned),
    }
    return cleaned, stats


def load_and_clean_dataset(csv_path: str | Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load the college FAQ CSV dataset with Pandas and clean invalid records.

    Args:
        csv_path: Path to the CSV file.

    Returns:
        Tuple of (cleaned DataFrame, cleaning statistics).

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If the dataset has no valid rows after cleaning.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    raw_df = pd.read_csv(path, dtype=str, keep_default_na=True)
    cleaned_df, stats = clean_faq_dataframe(raw_df)

    if cleaned_df.empty:
        raise ValueError(f"No valid FAQ records found in dataset: {path}")

    return cleaned_df, stats


def prepare_documents(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert cleaned FAQ rows into searchable text documents with metadata.

    Args:
        df: Cleaned FAQ DataFrame.

    Returns:
        List of document dictionaries ready for embedding and retrieval.
    """
    documents: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        document_text = (
            f"Category: {row['category']}\n"
            f"Question: {row['question']}\n"
            f"Answer: {row['answer']}\n"
            f"Contact Office: {row['contact_office']}"
        )
        documents.append(
            {
                "faq_id": str(row["faq_id"]),
                "category": str(row["category"]),
                "question": str(row["question"]),
                "answer": str(row["answer"]),
                "contact_office": str(row["contact_office"]),
                "document_text": document_text,
            }
        )
    return documents
