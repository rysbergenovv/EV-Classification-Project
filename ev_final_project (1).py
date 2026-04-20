import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def ensure_output_dirs(base_dir: Path) -> tuple[Path, Path]:
    results_dir = base_dir / "results"
    figures_dir = base_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    return results_dir, figures_dir


def load_dataset(base_dir: Path) -> pd.DataFrame:
    dataset_path = base_dir / "Electric_Vehicle_Population_Data.xlsx"
    if not dataset_path.exists():
        raise FileNotFoundError(
            "Electric_Vehicle_Population_Data.xlsx was not found. "
            "Place the dataset in the project root folder before running the script."
        )
    return pd.read_excel(dataset_path)


def create_range_category(series: pd.Series) -> pd.Series:
    bins = [-np.inf, 100, 250, np.inf]
    labels = ["Low", "Medium", "High"]
    categorized = pd.cut(series.fillna(series.median()), bins=bins, labels=labels)
    return categorized.astype(str)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    removable_columns = [
        "VIN (1-10)",
        "DOL Vehicle ID",
        "Vehicle Location",
        "2020 Census Tract",
        "Legislative District",
    ]
    existing_remove = [col for col in removable_columns if col in df.columns]
    df = df.drop(columns=existing_remove, errors="ignore")

    # Remove accidental spreadsheet-noise columns if present
    noisy_candidates = []
    for col in df.columns:
        non_null_count = df[col].notna().sum()
        if non_null_count <= 2:
            noisy_candidates.append(col)
    if noisy_candidates:
        df = df.drop(columns=noisy_candidates, errors="ignore")

    df = df.drop_duplicates()

    # Keep only rows with target label
    target_col = "Electric Vehicle Type"
    df = df.dropna(subset=[target_col])

    # Standardize text
    for col in ["Make", "Model", target_col]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # Numeric conversions
    for col in ["Model Year", "Electric Range", "Base MSRP"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Add discretized feature used in the report
    df["Range category"] = create_range_category(df["Electric Range"])

    return df


def make_figures(df: pd.DataFrame, figures_dir: Path) -> None:
    make_counts = df["Make"].value_counts().head(10).sort_values()
    plt.figure(figsize=(8, 5))
    make_counts.plot(kind="barh")
    plt.title("Top 10 EV Makes in the Dataset")
    plt.xlabel("Count")
    plt.ylabel("Make")
    plt.tight_layout()
    plt.savefig(figures_dir / "top_ev_makes.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    df["Model Year"].dropna().plot(kind="hist", bins=18)
    plt.title("Vehicle Model Year Distribution")
    plt.xlabel("Model Year")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(figures_dir / "model_year_distribution.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    df["Electric Vehicle Type"].value_counts().plot(kind="bar")
    plt.title("Electric Vehicle Type Distribution")
    plt.xlabel("Vehicle Type")
    plt.ylabel("Count")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(figures_dir / "target_class_distribution.png", dpi=300)
    plt.close()


def build_balanced_sample(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    bev_label = "Battery Electric Vehicle (BEV)"
    phev_label = "Plug-in Hybrid Electric Vehicle (PHEV)"

    bev = df[df[target_col] == bev_label]
    phev = df[df[target_col] == phev_label]

    if bev.empty or phev.empty:
        raise ValueError("Both BEV and PHEV classes must be present in the dataset.")

    bev_n = min(20000, len(bev))
    phev_n = min(20000, len(phev))

    bev_sample = bev.sample(n=bev_n, random_state=42)
    phev_sample = phev.sample(n=phev_n, random_state=42)

    balanced = pd.concat([bev_sample, phev_sample], axis=0)
    balanced = balanced.sample(frac=1, random_state=42).reset_index(drop=True)
    return balanced


def train_and_evaluate(df: pd.DataFrame, results_dir: Path, figures_dir: Path) -> None:
    feature_cols = [
        "Model Year",
        "Make",
        "Model",
        "Electric Range",
        "Base MSRP",
        "Range category",
    ]
    target_col = "Electric Vehicle Type"

    balanced_df = build_balanced_sample(df[feature_cols + [target_col]], target_col)

    X = balanced_df[feature_cols]
    y = balanced_df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    numeric_features = ["Model Year", "Electric Range", "Base MSRP"]
    categorical_features = ["Make", "Model", "Range category"]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=sorted(y.unique()))

    metrics_df = pd.DataFrame(
        {
            "Metric": ["Accuracy", "Weighted F1-score", "Test sample size"],
            "Value": [round(accuracy, 4), round(report["weighted avg"]["f1-score"], 4), len(y_test)],
        }
    )
    metrics_df.to_csv(results_dir / "model_metrics.csv", index=False)

    report_df = pd.DataFrame(report).transpose().reset_index().rename(columns={"index": "Class"})
    report_df.to_csv(results_dir / "classification_report.csv", index=False)

    cm_df = pd.DataFrame(cm, index=sorted(y.unique()), columns=sorted(y.unique()))
    cm_df.to_csv(results_dir / "confusion_matrix.csv")

    summary_rows = [
        ["Rows after cleaning", len(df)],
        ["Columns after cleaning", len(df.columns)],
        ["States represented", df["State"].nunique() if "State" in df.columns else "N/A"],
        ["Counties represented", df["County"].nunique() if "County" in df.columns else "N/A"],
        ["Vehicle makes", df["Make"].nunique()],
        ["Vehicle models", df["Model"].nunique()],
        [
            "Model year range",
            f'{int(df["Model Year"].min())}-{int(df["Model Year"].max())}'
            if df["Model Year"].notna().any()
            else "N/A",
        ],
        ["Balanced sample size", len(balanced_df)],
    ]
    pd.DataFrame(summary_rows, columns=["Item", "Value"]).to_csv(
        results_dir / "dataset_overview.csv", index=False
    )

    missing_df = (
        df.isna()
        .sum()
        .reset_index()
        .rename(columns={"index": "Column", 0: "Missing Count"})
    )
    missing_df["Missing %"] = (missing_df["Missing Count"] / len(df) * 100).round(3)
    missing_df = missing_df[missing_df["Missing Count"] > 0].sort_values("Missing Count", ascending=False)
    missing_df.to_csv(results_dir / "missing_values_summary.csv", index=False)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=sorted(y.unique()))
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, colorbar=True)
    ax.set_title("Confusion Matrix - EV Type Classification")
    plt.tight_layout()
    plt.savefig(figures_dir / "confusion_matrix.png", dpi=300)
    plt.close(fig)

    print("Project completed successfully.")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Weighted F1-score: {report['weighted avg']['f1-score']:.4f}")
    print(f"Files saved to: {results_dir} and {figures_dir}")


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    results_dir, figures_dir = ensure_output_dirs(base_dir)
    raw_df = load_dataset(base_dir)
    clean_df = clean_data(raw_df)
    make_figures(clean_df, figures_dir)
    train_and_evaluate(clean_df, results_dir, figures_dir)


if __name__ == "__main__":
    main()
