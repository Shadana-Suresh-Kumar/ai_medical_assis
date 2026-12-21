import sqlite3
from pathlib import Path
import pandas as pd

csv_path = Path("data/diabetes_012_health_indicators_BRFSS2015.csv")
db_path = Path("data/health_risk.db")

df = pd.read_csv(csv_path)

with sqlite3.connect(db_path) as conn:
    df.to_sql("patient_indicators", conn, if_exists="replace", index=False)

    total_rows = conn.execute("SELECT COUNT(*) FROM patient_indicators;").fetchone()[0]
    class_counts = conn.execute("""
        SELECT Diabetes_012, COUNT(*) AS cnt
        FROM patient_indicators
        GROUP BY Diabetes_012
        ORDER BY Diabetes_012;
    """).fetchall()
    null_bmi = conn.execute("SELECT COUNT(*) FROM patient_indicators WHERE BMI IS NULL;").fetchone()[0]
    bmi_bounds = conn.execute("SELECT MIN(BMI), MAX(BMI) FROM patient_indicators;").fetchone()

print("Total rows:", total_rows)
print("Class counts (0=Low, 1=Medium, 2=High):", class_counts)
print("Null BMI count:", null_bmi)
print("Min / Max BMI:", bmi_bounds)