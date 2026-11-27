from pathlib import Path
import joblib
import pandas as pd
from src.train import add_features, evaluate_predictions, fit_and_predict_models, split_housing_data

def analyze_errors(
    x_test: pd.DataFrame,
    y_test: pd.Series,
    y_pred: pd.Series,
    top_n: int = 10,
) -> pd.DataFrame:

    report = x_test[["MedInc", "HouseAge", "AveRooms", "AveOccup", "Latitude", "Longitude"]].copy()
    report["actual"] = y_test
    report["predicted"] = y_pred
    report["residual"] = y_test - y_pred
    report["abs_error"] = report["residual"].abs()

    worst_rows = report.sort_values("abs_error", ascending=False).head(top_n)
    print(f"\nTop {top_n} largest errors (RFR):")
    print(worst_rows.to_string(index=True))

    capped_mask = y_test >= 5.0
    print("\nMean absolute error breakdown:")
    print(f"Capped rows (y_test >= 5.0, n = {capped_mask.sum()}): {report.loc[capped_mask, 'abs_error'].mean():.4f}")
    print(f"Uncapped rows (y_test < 5.0, n={(~capped_mask).sum()}): {report.loc[~capped_mask, 'abs_error'].mean():.4f}")

    return report

def verify_saved_model(
    model_path: str = "D:/ml_project/models/rfr_housing_pipeline.joblib",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, float]:

    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Saved model not found: {path}")

    loaded_pipeline = joblib.load(path)
    _, x_test, _, y_test = split_housing_data(test_size=test_size, random_state=random_state)
    x_test_featured = add_features(x_test)

    loaded_preds = pd.Series(
        loaded_pipeline.predict(x_test_featured),
        index=x_test.index,
        name="pred_loaded_rfr",
    )
    metrics = evaluate_predictions(y_test, loaded_preds)

    print(f"\nVerified saved model from: {path}")
    print(
        f"Loaded RFR (+features) -> "
        f"MAE: {metrics['mae']:.4f}, "
        f"RMSE: {metrics['rmse']:.4f}, "
        f"R2: {metrics['r2']:.4f}"
    )
    return metrics

if __name__ == "__main__":
    x_train, x_test, y_train, y_test = split_housing_data()
    x_train_featured = add_features(x_train)
    x_test_featured = add_features(x_test)

    preds = fit_and_predict_models(x_train_featured, y_train, x_test_featured, random_state=42)
    analyze_errors(x_test_featured, y_test, preds["rfr"], top_n=10)
    verify_saved_model()
