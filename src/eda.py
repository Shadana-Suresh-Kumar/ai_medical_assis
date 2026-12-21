from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

TRAIN_PATH = Path("data/processed/train.csv")
OUT_DIR = Path("reports/figures")
TARGET_COL = "Diabetes_012"


def run_eda(train_path: Path = TRAIN_PATH, out_dir: Path = OUT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(train_path)

    print("Shape:", df.shape)
    print("\nMissing values per column:\n", df.isna().sum()[df.isna().sum() > 0])
    print("\nTarget counts:\n", df[TARGET_COL].value_counts().sort_index())

    # 1. Target class distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x=TARGET_COL)
    plt.title("Risk Class Distribution (0=Low, 1=Medium, 2=High)")
    plt.tight_layout()
    plt.savefig(out_dir / "class_distribution.png", dpi=150)
    plt.close()

    # 2. BMI by risk class
    plt.figure(figsize=(6, 4))
    sns.boxplot(data=df, x=TARGET_COL, y="BMI")
    plt.title("BMI Across Risk Classes")
    plt.tight_layout()
    plt.savefig(out_dir / "bmi_by_class.png", dpi=150)
    plt.close()

    # 3. Correlation heatmap
    plt.figure(figsize=(14, 11))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, cmap="coolwarm", center=0, linewidths=0.3)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(out_dir / "correlation_heatmap.png", dpi=150)
    plt.close()

    # Top correlations with target
    target_corr = corr[TARGET_COL].drop(TARGET_COL).sort_values(key=abs, ascending=False)
    print("\nTop 8 features correlated with Diabetes_012:\n", target_corr.head(8))
    print(f"\nCharts saved to {out_dir}")


if __name__ == "__main__":
    run_eda()