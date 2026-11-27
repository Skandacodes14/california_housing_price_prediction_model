# California Housing Price Prediction

A compact end-to-end machine learning project for predicting **California district median house values** (`MedHouseVal`) using the `scikit-learn` California Housing dataset.

The project covers the complete ML workflow, including:

- Dataset loading and exploratory checks
- Feature engineering
- Model training and comparison
- Error analysis
- Model evaluation
- Diagnostic and comparison plots
- Saving the trained model as a reusable pipeline
- Serving predictions through a **FastAPI** web server

---

## 🎯 Project Goal

The goal of this project is to predict the median house value of California districts using demographic and housing-related features.

The target variable, `MedHouseVal`, is measured in units of **$100,000**.

Two regression approaches were compared:

- `LinearRegression`
- `RandomForestRegressor`

The project also investigates whether engineered features can improve model performance.

---

## 📊 Dataset

The project uses the **California Housing dataset** provided through `scikit-learn`.

### Dataset Overview

| Property | Value |
|---|---:|
| Total rows | 20,640 |
| Input features | 8 |
| Training rows | 16,512 |
| Test rows | 4,128 |
| Train/Test split | 80/20 |
| Missing values | 0 |

### Input Features

The original 8 features are:

| Feature | Description |
|---|---|
| `MedInc` | Median income in the district |
| `HouseAge` | Median house age |
| `AveRooms` | Average number of rooms |
| `AveBedrms` | Average number of bedrooms |
| `Population` | District population |
| `AveOccup` | Average household occupancy |
| `Latitude` | District latitude |
| `Longitude` | District longitude |

### Target

`MedHouseVal`

The target represents the median house value in units of **$100,000**.

Therefore:

```text
MedHouseVal = 5.0
```

approximately represents:

```text
$500,000
```

---

## 🔎 Key Dataset Findings

### Target Capping

The `MedHouseVal` target is capped at approximately:

```text
5.00001 ≈ $500,000
```

This cap has a noticeable effect on prediction error.

The observed MAE was:

| Row Type | MAE |
|---|---:|
| Capped rows | ~0.7270 |
| Uncapped rows | ~0.3073 |

This indicates that the highest-value properties are significantly harder to predict accurately, partly because the dataset does not distinguish values beyond its upper cap.

---

## 🧠 Feature Engineering

Two additional features were created to investigate whether derived housing relationships could improve model performance.

### `BrdmRatio`

The bedroom-to-room ratio:

```text
BrdmRatio = AveBedrms / AveRooms
```

This represents the proportion of average rooms that are bedrooms.

### `RmsPerPrsn`

The rooms-per-person feature:

```text
RmsPerPrsn = AveRooms / AveOccup
```

This provides an additional representation of the amount of room space relative to household occupancy.

These features were added **after the train/test split** to avoid data leakage during the experimental workflow.

---

## 🧪 Model Comparison

The following models were evaluated on the held-out **20% test set**.

| Model | Features | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| `LinearRegression` | Raw 8 features | 0.5332 | 0.7456 | 0.5758 |
| `LinearRegression` | + `BrdmRatio`, `RmsPerPrsn` | 0.4862 | 0.6753 | 0.6519 |
| `RandomForestRegressor` | Raw 8 features | 0.3278 | 0.5059 | 0.8047 |
| `RandomForestRegressor` | + `BrdmRatio`, `RmsPerPrsn` | **0.3281** | **0.5044** | **0.8059** |

### 🏆 Best Model

The strongest overall model was the:

**`RandomForestRegressor` with engineered features**

Performance on the test set:

```text
MAE  = 0.3281
RMSE = 0.5044
R²   = 0.8059
```

Because the target is measured in units of `$100,000`, an MAE of approximately `0.328` corresponds to an average absolute error of roughly:

```text
0.328 × $100,000 ≈ $32,800
```

So the model's average prediction error is approximately **$32.8k**.

---

## 📈 What the Experiments Showed

### Random Forest outperformed Linear Regression

Using the original 8 features:

```text
Linear Regression R²  = 0.5758
Random Forest R²      = 0.8047
```

The substantial improvement suggests that the relationship between the housing features and house prices is not purely linear.

`RandomForestRegressor` can capture non-linear relationships and feature interactions, making it considerably more effective for this dataset.

### Feature engineering helped Linear Regression

Adding `BrdmRatio` and `RmsPerPrsn` improved Linear Regression:

```text
MAE:  0.5332 → 0.4862
RMSE: 0.7456 → 0.6753
R²:   0.5758 → 0.6519
```

This demonstrates that carefully designed features can help a simpler model capture additional relationships in the data.

### Feature engineering had little effect on Random Forest

For Random Forest:

```text
R²: 0.8047 → 0.8059
```

The improvement was very small.

This suggests that Random Forest was already able to learn much of the useful information contained in the original features.

---

## 📊 Visualization & Error Analysis

The project generates comparison and diagnostic plots in:

```text
reports/figures/
```

These visualizations are used to examine:

- Model performance
- Prediction errors
- Actual vs. predicted values
- Differences between regression models
- Error behaviour across the dataset

The evaluation workflow also performs additional error analysis, including comparison of capped and uncapped target values.

---

## 🌐 FastAPI Web Server

The trained model is exposed through a **FastAPI** application.

The server provides:

- Model performance summary
- Generated charts
- Live house-value predictions

Start the server with:

```bash
uvicorn app.main:app --reload
```

Once running, open:

```text
http://127.0.0.1:8000
```

in a browser.

The API also provides a `/predict` endpoint that accepts the required housing features and returns a model prediction.

---

## 🗂️ Project Structure

```text
housing-price-ml/
│
├── app/
│   └── main.py
│       # FastAPI server for model summary and live predictions
│
├── models/
│   └── rfr_housing_pipeline.joblib
│       # Saved RandomForestRegressor pipeline
│
├── notes/
│   └── experiments.md
│       # Experiment notes and observations
│
├── reports/
│   └── figures/
│       # Generated comparison and diagnostic charts
│
├── src/
│   ├── load_data.py
│   │   # Dataset loading and exploratory checks
│   │
│   ├── train.py
│   │   # Train/test split, feature engineering,
│   │   # model training and saving
│   │
│   ├── evaluate.py
│   │   # Error analysis and saved-model verification
│   │
│   └── plots.py
│       # Model comparison and diagnostic plot generation
│
├── .gitignore
├── README.md
└── requirements.txt
```

---

## ⚙️ Setup & Usage

### 1. Install Dependencies

Clone the repository and install the required Python packages:

```bash
pip install -r requirements.txt
```

### 2. Train the Models

Run the training module:

```bash
python -m src.train
```

This performs the train/test split, feature engineering, model training, comparison, and saves the selected Random Forest pipeline.

The saved model is stored in:

```text
models/rfr_housing_pipeline.joblib
```

### 3. Run Evaluation

Run the evaluation module:

```bash
python -m src.evaluate
```

This performs error analysis and verifies that the saved model can be loaded and used successfully.

### 4. Generate Plots

Generate the model comparison and diagnostic visualizations:

```bash
python -m src.plots
```

Generated figures are stored in:

```text
reports/figures/
```

### 5. Start the FastAPI Server

Start the web server:

```bash
uvicorn app.main:app --reload
```

Then open:

```text
http://127.0.0.1:8000
```

---

## 🔄 Project Workflow

The complete workflow can be summarized as:

```text
                    California Housing Dataset
                              │
                              ▼
                        Load & Explore
                              │
                              ▼
                       Train/Test Split
                              │
                              ▼
                      Feature Engineering
                    ┌─────────┴─────────┐
                    ▼                   ▼
             Linear Regression   Random Forest
                    │                   │
                    └─────────┬─────────┘
                              ▼
                       Model Evaluation
                              │
                    ┌─────────┴─────────┐
                    ▼                   ▼
              Error Analysis      Comparison Plots
                              │
                              ▼
                    Save Best Pipeline
                              │
                              ▼
                       FastAPI Server
                              │
                              ▼
                       Live Predictions
```

---

## 🛠️ Technologies Used

- **Python** — Programming language
- **pandas** — Data manipulation and analysis
- **NumPy** — Numerical operations
- **scikit-learn** — Machine learning and evaluation
- **Matplotlib / Seaborn** — Data visualization
- **Joblib** — Model serialization
- **FastAPI** — Web API
- **Uvicorn** — ASGI server

---

## 📏 Evaluation Metrics

The models are evaluated using three primary regression metrics.

### Mean Absolute Error (MAE)

Measures the average absolute difference between actual and predicted values.

**Lower is better.**

```text
MAE = 0
```

would represent perfect predictions.

### Root Mean Squared Error (RMSE)

Measures the square root of the average squared prediction error.

RMSE gives greater weight to larger errors.

**Lower is better.**

### R² Score

Measures the proportion of variance in the target that is explained by the model.

A score closer to `1.0` indicates stronger predictive performance.

**Higher is better.**

---

## 🏁 Final Result

The project achieved its strongest performance using a **RandomForestRegressor** with the engineered features.

```text
MAE  ≈ 0.328
RMSE ≈ 0.504
R²   ≈ 0.806
```

Since `MedHouseVal` is measured in `$100,000` units, the MAE corresponds to an average prediction error of approximately:

**$32.8k**

The experiments also demonstrated that:

- Random Forest substantially outperformed Linear Regression.
- Feature engineering significantly improved Linear Regression.
- Feature engineering produced only a marginal improvement for Random Forest.
- The target-value cap contributes to considerably higher errors for high-value districts.
- The trained model can be persisted as a reusable pipeline and served through a FastAPI application.

---

## 📚 Experiment Log

Detailed experiment results, dataset observations, and error-analysis findings are documented in:

```text
notes/experiments.md
```

This project was built to demonstrate an end-to-end machine learning workflow — from raw data and experimentation to model evaluation, visualization, model persistence, and API deployment.