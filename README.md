# Bangladesh Apartment Rent Predictor

An end-to-end machine learning application designed to estimate monthly apartment rental prices in Dhaka and Chattogram, Bangladesh.

## Live Application

[Launch Bangladesh Rent Predictor](https://bangladesh-rent-predictor.streamlit.app/)

## Project Overview

The system predicts monthly apartment rent in BDT based on property characteristics and geographical location.

## Features

- Monthly rent prediction using a trained machine learning model.
- Support for 92 locations across Dhaka and Chattogram.
- Dynamic city and neighbourhood selection.
- Custom apartment size, bedroom and bathroom inputs.
- Interactive web interface using Streamlit.
- Model performance metrics displayed within the application.

## Dataset

- Source: [Property Listing Data in Bangladesh](https://www.kaggle.com/datasets/ijajdatanerd/property-listing-data-in-bangladesh)
- Original records: 7,557
- Apartment records: 7,489
- Coverage: Dhaka and Chattogram
- Target variable: Monthly rental price in BDT

## Methodology

1. Dataset collection and exploratory data analysis.
2. Data cleaning and numerical conversion.
3. Location-based feature engineering.
4. Group-based training, validation and testing split.
5. Regression model comparison.
6. Hyperparameter tuning using RandomizedSearchCV.
7. Log transformation of the target variable.
8. Final model evaluation and deployment.

## Model Comparison

| Model | Validation MAE (BDT) | R² |
|---|---:|---:|
| Dummy Regressor | 16,386.85 | -0.0874 |
| Linear Regression | 9,870.68 | 0.7888 |
| Ridge Regression | 9,871.89 | 0.7894 |
| Random Forest | 6,964.17 | 0.8392 |
| XGBoost | 6,313.98 | 0.8339 |
| **Tuned Log XGBoost** | **5,592.96** | **0.8742** |

## Final Test Results

| Metric | Value |
|---|---:|
| Test records | 1,598 |
| R² Score | 0.8647 |
| MAE | BDT 6,171.49 |
| RMSE | BDT 15,697.58 |
| MAPE | 15.93% |
| Negative predictions | 0 |

## Technology Stack

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Streamlit
- GitHub

## Project Structure

- `app.py` — Streamlit web application
- `model.joblib` — Trained machine learning pipeline
- `metadata.json` — Supported locations and model information
- `requirements.txt` — Python dependencies

## Run Locally

Clone the repository, install the dependencies using `pip install -r requirements.txt`, and launch the application using `streamlit run app.py`.

## Limitations

The model is trained on historical apartment listing data from Dhaka and Chattogram. Predictions are estimates and may differ from current rental prices. The system does not account for all factors, such as building age, furnishing, parking availability or property condition.

## Future Improvements

- Collect more recent rental data.
- Expand coverage to other cities in Bangladesh.
- Incorporate additional property features.
- Introduce model explainability using SHAP.
- Implement automated model retraining.

## Developer

[CodedByAlvi](https://github.com/CodedByAlvi)
