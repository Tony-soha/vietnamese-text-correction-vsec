
import unicodedata
import pandas as pd


def normalize_text(text):
    """
    Chuan hoa Unicode va khoang trang.
    """

    text = str(text)

    # Chuan hoa Unicode NFC
    text = unicodedata.normalize("NFC", text)

    # Loai bo khoang trang dau va cuoi
    text = text.strip()

    # Gom nhieu khoang trang thanh mot
    text = " ".join(text.split())

    return text


def preprocess_dataframe(df):

    # Kiem tra cot
    required_columns = [
        "input_text",
        "target_text"
    ]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Thieu cot: {col}")

    # Loai bo du lieu rong
    df = df.dropna(
        subset=required_columns
    ).copy()

    # Chuan hoa van ban
    for col in required_columns:
        df[col] = df[col].apply(normalize_text)

    # Loai bo cac dong rong
    df = df[
        (df["input_text"] != "") &
        (df["target_text"] != "")
    ]

    # Loai bo cac cap trung lap
    df = df.drop_duplicates(
        subset=required_columns
    )

    return df.reset_index(drop=True)
