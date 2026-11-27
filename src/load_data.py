from sklearn.datasets import fetch_california_housing
import pandas as pd


def load_housing_data(as_frame: bool = True):
    """Fetch California Housing features and target."""
    dataset = fetch_california_housing(as_frame=as_frame)
    return dataset.data, dataset.target


def summarize_data(X: pd.DataFrame, y: pd.Series) -> None:
    """Print basic shape, missing values, summary stats, and skewness."""
    print(f"Features shape: {X.shape}")
    print(f"Missing values:\n{X.isna().sum()}\n")
    print(f"Features summary:\n{X.describe().T[['min', '50%', 'mean', 'max']]}\n")
    print(f"Features skewness:\n{X.skew()}\n")
    print(f"Target shape: {y.shape}")
    print(f"Target summary:\n{y.describe()}\n")
    print(f"Target skewness: {y.skew():.4f}\n")


if __name__ == "__main__":
    features, target = load_housing_data(as_frame=True)
    summarize_data(features, target)