import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

def load_raw(filename: str) -> pd.DataFrame:
    """Load a CSV from data/raw/."""
    path = DATA_DIR / "raw" / filename
    return pd.read_csv(path)

def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase and strip whitespace from column names."""
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df