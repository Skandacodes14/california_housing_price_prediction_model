from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def plot_metric_comparison(
    results_df: pd.DataFrame,
    output_dir: str = "D:/ml_project/reports/figures",
) -> Path:
    """Save a bar chart comparing MAE, RMSE, and R2 across models."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    file_path = out_path / "model_metrics_comparison.png"

    ax = results_df[["mae", "rmse", "r2"]].plot(kind="bar", figsize=(8, 4.5))
    ax.set_title("Model Comparison Across Metrics")
    ax.set_ylabel("Score")
    ax.set_xticklabels(results_df.index, rotation=20, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(file_path, dpi=150)
    plt.close()
    return file_path


def plot_actual_vs_predicted(
    y_true: pd.Series,
    y_pred: pd.Series,
    output_dir: str = "D:/ml_project/reports/figures",
) -> Path:
    """Save a scatter plot of actual vs. predicted housing values."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    file_path = out_path / "actual_vs_predicted.png"

    plt.figure(figsize=(6.5, 6))
    plt.scatter(y_true, y_pred, alpha=0.35, s=12)
    min_val = min(float(y_true.min()), float(y_pred.min()))
    max_val = max(float(y_true.max()), float(y_pred.max()))
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--", color="red")
    plt.xlabel("Actual MedHouseVal ($100k)")
    plt.ylabel("Predicted MedHouseVal ($100k)")
    plt.title("Actual vs. Predicted (Random Forest)")
    plt.tight_layout()
    plt.savefig(file_path, dpi=150)
    plt.close()
    return file_path


if __name__ == "__main__":
    from src.train import add_features, evaluate_predictions, fit_and_predict_models, split_housing_data

    x_train, x_test, y_train, y_test = split_housing_data()
    preds_raw = fit_and_predict_models(x_train, y_train, x_test, random_state=42)

    x_train_feat = add_features(x_train)
    x_test_feat = add_features(x_test)
    preds_feat = fit_and_predict_models(x_train_feat, y_train, x_test_feat, random_state=42)

    results_df = pd.DataFrame(
        {
            "LR (raw)": evaluate_predictions(y_test, preds_raw["lr"]),
            "LR (+ratios)": evaluate_predictions(y_test, preds_feat["lr"]),
            "RFR (raw)": evaluate_predictions(y_test, preds_raw["rfr"]),
            "RFR (+ratios)": evaluate_predictions(y_test, preds_feat["rfr"]),
        }
    ).T

    p1 = plot_metric_comparison(results_df)
    p2 = plot_actual_vs_predicted(y_test, preds_feat["rfr"])
    print(f"Saved: {p1.resolve()}")
    print(f"Saved: {p2.resolve()}")