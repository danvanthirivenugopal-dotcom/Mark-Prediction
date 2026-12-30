import argparse
from pathlib import Path
import tkinter as tk

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parent / "2.Dataset.txt"
FEATURE_COLUMNS = ["study_hours"]
TARGET_COLUMN = "mark_pct"


def load_data(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the study hours dataset from CSV."""
    df = pd.read_csv(data_path)
    if TARGET_COLUMN not in df.columns and "mark" in df.columns:
        df[TARGET_COLUMN] = df["mark"]
    return df


def train_model(data: pd.DataFrame) -> LinearRegression:
    """Train a Linear Regression model on the provided dataset."""
    X = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN]
    model = LinearRegression()
    model.fit(X, y)
    return model


def predict_mark_value(model: LinearRegression, hours: float) -> float:
    """Predict marks for study hours in [0, 12], clamped to [1, 100]."""
    if not (0 <= hours <= 12):
        raise ValueError("Study hours must be between 0 and 12")
    input_df = pd.DataFrame([[hours]], columns=FEATURE_COLUMNS)
    prediction = float(model.predict(input_df)[0])
    return max(1.0, min(100.0, prediction))


def evaluate_model(data: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> None:
    """Print full-data fit metrics and an 80/20 train/test split evaluation."""
    X = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN]

    full_model = train_model(data)
    full_preds = full_model.predict(X)
    print(f"Dataset rows: {len(data)} (duplicates: {int(data.duplicated().sum())})")
    print(
        "Full-data fit: "
        f"coef={full_model.coef_[0]:.4f}, intercept={full_model.intercept_:.4f}, "
        f"MAE={mean_absolute_error(y, full_preds):.4f}, "
        f"RMSE={root_mean_squared_error(y, full_preds):.4f}, "
        f"R2={r2_score(y, full_preds):.4f}"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    split_model = LinearRegression().fit(X_train, y_train)
    test_preds = split_model.predict(X_test)
    print(
        f"Holdout split ({int((1 - test_size) * 100)}/{int(test_size * 100)}, "
        f"seed={random_state}, train={len(X_train)}, test={len(X_test)}): "
        f"coef={split_model.coef_[0]:.4f}, intercept={split_model.intercept_:.4f}, "
        f"MAE={mean_absolute_error(y_test, test_preds):.4f}, "
        f"RMSE={root_mean_squared_error(y_test, test_preds):.4f}, "
        f"R2={r2_score(y_test, test_preds):.4f}"
    )


def launch_gui(model: LinearRegression) -> None:
    """Open the Tkinter GUI for interactive marks prediction."""

    def predict_marks() -> None:
        try:
            hours = float(entry.get())
        except ValueError:
            result_label.config(text="Please enter a valid number")
            return

        if not (0 <= hours <= 12):
            result_label.config(text="Enter hours between 0 and 12")
            return

        prediction = predict_mark_value(model, hours)
        result_label.config(text=f"Predicted Marks: {prediction:.2f}")

    window = tk.Tk()
    window.title("Study Hours vs Marks Predictor")
    window.geometry("300x200")

    label = tk.Label(window, text="Enter Study Hours")
    label.pack(pady=10)

    entry = tk.Entry(window)
    entry.pack()

    button = tk.Button(window, text="Predict Marks", command=predict_marks)
    button.pack(pady=10)

    result_label = tk.Label(window, text="")
    result_label.pack(pady=10)

    window.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Study Hours vs Marks Predictor")
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Train and print full-data and 80/20 holdout evaluation metrics without opening the GUI.",
    )
    parser.add_argument(
        "--hours",
        type=float,
        help="Predict marks for the given study hours (0-12) without opening the GUI.",
    )
    args = parser.parse_args()

    data = load_data()
    model = train_model(data)

    if args.evaluate:
        evaluate_model(data)

    if args.hours is not None:
        try:
            prediction = predict_mark_value(model, args.hours)
        except ValueError:
            parser.error("Enter hours between 0 and 12")
        print(f"Study Hours: {args.hours} -> Predicted Marks: {prediction:.2f}")

    if not args.evaluate and args.hours is None:
        launch_gui(model)


if __name__ == "__main__":
    main()
