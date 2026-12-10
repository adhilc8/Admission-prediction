"""Shared data cleaning and feature definitions for the KEAM cutoff model."""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "keam_2025_cutoffs.csv"
MODEL_PATH = Path(__file__).parent / "keam_model.joblib"
FEATURES = ["course", "college_code", "college_type", "category"]
TARGET = "closing_rank"


def load_clean_data(path=DATA):
    """Load the cutoff CSV and fix the messy columns.

    - Some rows have a college name in the college_type column; the real type
      (G = government, S = self-financing, N = NRI/other) is recovered from the
      other rows of the same college code.
    - Line breaks that came from parsing the PDF are removed from text columns.
    """
    df = pd.read_csv(path, encoding="utf-8-sig")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET])

    valid_types = df[df.college_type.isin(["G", "S", "N"])]
    type_by_college = valid_types.groupby("college_code").college_type.agg(lambda s: s.mode()[0])
    df["college_type"] = df.college_code.map(type_by_college)
    df = df.dropna(subset=["college_type"])

    for col in ["course", "college_name"]:
        df[col] = df[col].str.replace("\n", " ", regex=False).str.strip()
    return df.reset_index(drop=True)
