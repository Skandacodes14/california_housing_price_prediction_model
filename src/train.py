import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from pathlib import Path
import joblib

def split_housing_data(
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    dataset = fetch_california_housing(as_frame=True)
    x: pd.DataFrame = dataset.data
    y: pd.Series = dataset.target

    return train_test_split(x, y, test_size=test_size, random_state=random_state)

def fit_and_predict_models(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    random_state: int = 42,
) -> dict[str, pd.Series]:

    lr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', LinearRegression()),
    ])
    lr_pipeline.fit(x_train, y_train)

    rf_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', RandomForestRegressor(random_state=random_state)),
    ])
    rf_pipeline.fit(x_train, y_train)

    return{
        "lr": pd.Series(lr_pipeline.predict(x_test), index=x_test.index, name="pred_lr"),
        "rfr": pd.Series(rf_pipeline.predict(x_test), index=x_test.index, name="pred_rfr"),
    }

def evaluate_predictions(
    y_true: pd.Series,
    y_pred: pd.Series,
) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(1 - ((y_true - y_pred) ** 2).sum() / ((y_true - y_true.mean()) ** 2).sum()),
    }

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    bedroom_ratio = out["AveBedrms"] / out["AveRooms"]
    rooms_per_person = out["AveRooms"] / out["AveOccup"]
    out["BrdmRatio"] = bedroom_ratio
    out["RmsPerPrsn"] = rooms_per_person
    return out

def save_model(model: Pipeline, output_path: str = "D:/ml_project/models/rfr_housing_pipeline.joblib") -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path

if __name__ == "__main__":
    x_train, x_test, y_train, y_test = split_housing_data()
    preds = fit_and_predict_models(x_train, y_train, x_test)

    lr_metrics = evaluate_predictions(y_test, preds["lr"])
    rfr_metrics = evaluate_predictions(y_test, preds["rfr"])

    print("Comparison of both methods")
    print(f"MAE  -> LR: {lr_metrics['mae']:.4f}, RFR: {rfr_metrics['mae']:.4f}")
    print(f"RMSE -> LR: {lr_metrics['rmse']:.4f}, RFR: {rfr_metrics['rmse']:.4f}")
    print(f"R2   -> LR: {lr_metrics['r2']:.4f}, RFR: {rfr_metrics['r2']:.4f}")

    x_test = add_features(x_test)
    x_train = add_features(x_train)

    new_preds = fit_and_predict_models(x_train, y_train, x_test)

    new_lr_metrics = evaluate_predictions(y_test, new_preds["lr"])
    new_rfr_metrics = evaluate_predictions(y_test, new_preds["rfr"])

    print("Comparison of both methods after adding features")
    print(f"MAE  -> LR: {new_lr_metrics['mae']:.4f}, RFR: {new_rfr_metrics['mae']:.4f}")
    print(f"RMSE -> LR: {new_lr_metrics['rmse']:.4f}, RFR: {new_rfr_metrics['rmse']:.4f}")
    print(f"R2   -> LR: {new_lr_metrics['r2']:.4f}, RFR: {new_rfr_metrics['r2']:.4f}")

    print("\nBest Model Training: \n")
    best_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', RandomForestRegressor(random_state=42)),
    ])
    best_pipeline.fit(x_train, y_train)

    best_y_pred = pd.Series(
        best_pipeline.predict(x_test),
        index=x_test.index,
        name="pred_best_rfr",
    )
    best_rfr_metrics = evaluate_predictions(y_test, best_y_pred)

    print(
        f"Best RFR (+features) -> "
        f"MAE: {best_rfr_metrics['mae']:.4f}, "
        f"RMSE: {best_rfr_metrics['rmse']:.4f}, "
        f"R2: {best_rfr_metrics['r2']:.4f}"
    )

    saved_path = save_model(best_pipeline, output_path="D:/ml_project/models/rfr_housing_pipeline.joblib")
    print(f"Saved best model pipeline to: {saved_path}")