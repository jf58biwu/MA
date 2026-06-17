import pandas as pd
from src.utils import clean_column_names

def test_clean_column_names_lowercases():
    df = pd.DataFrame(columns=["First Name", "Last Name", "AGE"])
    result = clean_column_names(df)
    assert list(result.columns) == ["first_name", "last_name", "age"]

def test_clean_column_names_strips_spaces():
    df = pd.DataFrame(columns=["  name  ", " value"])
    result = clean_column_names(df)
    assert list(result.columns) == ["name", "value"]