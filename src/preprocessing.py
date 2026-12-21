import sqlite3
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

DB_PATH = Path("data/health_risk.db")
TABLE_NAME = "patient_indicators"
TARGET_COL = "Diabetes_012"
OUT_DIR = Path("data/processed")


def load_raw_data(db_path: Path = DB_PATH, table_name: str = TABLE_NAME) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(f"SELECT * FROM {table_name};", conn)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.drop_duplicates().copy()
    cleaned[TARGET_COL] = cleaned[TARGET_COL].round().astype(int)

    # Keep BMI within reasonable bounds (10 to 120)
    cleaned = cleaned[(cleaned["BMI"] >= 10) & (cleaned["BMI"] <= 120)].copy()

    # Cast binary/integer indicator columns cleanly
    for col in cleaned.columns:
        if col != "BMI":
            cleaned[col] = cleaned[col].round().astype(int)

    return cleaned


def split_and_save(df: pd.DataFrame, out_dir: Path = OUT_DIR, random_state: int = 42):
    out_dir.mkdir(parents=True, exist_ok=True)

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    # 70% train, 15% validation, 15% test (stratified for 3 classes)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )

    X_train.assign(**{TARGET_COL: y_train}).to_csv(out_dir / "train.csv", index=False)
    X_val.assign(**{TARGET_COL: y_val}).to_csv(out_dir / "val.csv", index=False)
    X_test.assign(**{TARGET_COL: y_test}).to_csv(out_dir / "test.csv", index=False)

    print(f"Cleaned rows: {len(df)}")
    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")


if __name__ == "__main__":
    raw_df = load_raw_data()
    cleaned_df = clean_data(raw_df)
    split_and_save(cleaned_df)