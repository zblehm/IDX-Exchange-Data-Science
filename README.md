# IDX-Exchange-Data-Science

## Overview

This repository contains a data science and machine learning project completed during my internship with **IDX Exchange**, with a primary focus on developing an Automated Valuation Model (AVM) for residential properties in California.

The project combines:

- Real estate transaction data
- Spatial feature engineering
- Comparable sale analysis
- Time-aware aggregation methods
- Machine learning valuation models
- Interactive Streamlit deployment

The final application allows users to estimate the value of a residential property anywhere in California using an XGBoost-based valuation model.

---

## California Home Price Prediction Application

The repository includes a Streamlit application located in:

```text
ca-home-price-app/
```

The application provides:

- Address autocomplete
- Home value prediction
- Interactive Map visualization
- Nearby comparable sales
- XGBoost-based valuations
- PostgreSQL backend
- Docker-based local deployment

Users enter a California property address and receive:

- Predicted home value
- Location of the subject property
- Nearby comparable sales used by the model
- Property details and valuation inputs

---

## Application Screenshots

### Home Search Interface

![Alt text](screenshots/app_interface.png?raw=true "Application Interface")

### Valuation Results with Map

![Alt text](screenshots/app_interface.png?raw=true "Application Example Results")


---

## Project Objectives

The primary goals of this project were to:

1. Develop a robust Automated Valuation Model (AVM) for California residential properties.
2. Explore multiple machine learning approaches for home price prediction.
3. Create time-valid feature engineering pipelines that avoid data leakage.
4. Implement comparable-sale based features similar to those used in professional valuation systems.
5. Build an end-to-end user-facing application for generating home value estimates.

---

## Machine Learning Models Evaluated

The following regression models were trained and evaluated:

### Linear Regression

Used as a baseline model.

Advantages:

- Highly interpretable
- Fast training
- Provides a benchmark for more sophisticated models

### Decision Tree Regressor

Captures nonlinear relationships and interactions among features.

### Random Forest Regressor

Ensemble approach that improves stability and reduces overfitting compared to a single decision tree.

### XGBoost Regressor

Final production model used in the Streamlit application.

Hyperparameters explored included:

- max_depth
- learning_rate
- n_estimators

---

## Feature Engineering

A significant portion of the project involved creating features that mimic the valuation process used by real estate professionals.

### Property Features

- BedroomsTotal
- BathroomsTotalInteger
- LivingArea
- LotSizeSquareFeet
- Property age
- Bed-to-bath ratio

### Neighborhood Features

ZIP-level market characteristics:

- ZIP median sale price
- ZIP median price per square foot
- ZIP market trend features

### Comparable Sale Features

Spatial comparable-sale analysis:

- Generic Comparable
-- K-nearest-neighbor (KNN) median sale price
-- KNN median price per square foot
- Similar Comparable (filters to sales with the same numner of bedrooms & bathrooms and similar (+/- 10%) lving area )
-- Similar-home KNN median sale price
-- Similar-home KNN median price per square foot

Comparable sales were calculated using historical transactions only to maintain time validity and avoid information leakage.

---

## Production Feature Set

The Streamlit application currently uses an XGBoost model trained on a subset of the best performing mdoel features set. Specifically the application uses:

```python
[
    "BedroomsTotal",
    "BathroomsTotalInteger",
    "bed_bath_ratio",
    "LivingArea",
    "LotSizeSquareFeet",
    "knn_5_similar_median_price",
    "knn_5_median_price",
    "knn_5_similar_median_ppsqft",
    "knn_5_median_ppsqft",
    "zip_median_price",
    "zip_median_ppsqft"
]
```

---

## Model Evaluation

Model performance was evaluated using:

- R-Squared
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- MAPE (Mean Absolute Percentage Error)
- MdAPE (Median Absolute Percentage Error)

Additional analyses included:

- Performance by price quartile
- Performance by bedroom/bathroom combinations
- Percent of predictions within defined error thresholds

---

## Final Model Results (Test Set)

The final model (full features set) evaluations are given below. Models were tuned using a train/validation/test split.
Once the optimal parameters for each model was found, the model was retrained on train + validation and evaluated using the test set.

Example:

| Model | R-Squared | MAE | RMSE | MAPE (%) | MdAPE (%) |
|---------|---------|---------|---------|---------|---------|
| Linear Regression | 0.8988 | $162,633 | $291,787 |13.68 | 10.03 |
| Decision Tree | 0.8858 | $162,442 | $309,732 | 12.52 | 8.39 |
| Random Forest | 0.8992 | $153,591 | $291,021 | 11.95 | 7.94 |
| XGBoost | 0.9188 | $138,979 | $261,166 | 10.99 | 7.60 |

---

## Repository Structure

```text
IDX-Exchange-Data-Science/
│
├── notebooks/
│
├── data/
│
├── models/
│
├── outputs/
│
├── ca-home-price-app/
│   │
│   ├── app.py
│   ├── features.py
│   ├── ingest.py
│   ├── requirements.txt
│   ├── docker-compose.yml
│   │
│   ├── data/
│   ├── model/
│   └── ...
│
└── README.md
```

---

## Technology Stack

### Data Science

- Python
- Pandas
- NumPy
- Scikit-Learn
- XGBoost

### Visualization

- Matplotlib
- Seaborn

### Geospatial Analysis

- GeoPandas
- Scikit-Learn KNN

### Application Layer

- Streamlit

### Database

- PostgreSQL

### Infrastructure

- Docker
- Docker Compose

---

## Installation

### Clone Repository

```bash
git clone https://github.com/zblehm/IDX-Exchange-Data-Science.git

cd IDX-Exchange-Data-Science
```

### Create Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

Windows:

```bash
.venv\Scripts\activate
```

Mac/Linux:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r ca-home-price-app/requirements.txt
```

---

## Database Setup

The application relies on a PostgreSQL database populated with California property data.

### Start PostgreSQL

From the application directory:

```bash
cd ca-home-price-app

docker compose up -d
```

or

```bash
docker-compose up -d
```

depending on your Docker installation.

### Load Data

After the database is running, execute:

```bash
python ingest.py
```

This script:

1. Creates the required database tables.
2. Loads the property data.
3. Builds the local dataset used by the application.

TODO: Update with any additional ingestion steps or environment variables.

---

## Running the Streamlit Application

Navigate to the application directory:

```bash
cd ca-home-price-app
```

Start Streamlit:

```bash
streamlit run app.py
```

Streamlit will provide a local URL similar to:

```text
http://localhost:8501
```

Open the URL in your browser (this should happen automatically) and begin generating property value estimates.

---

## Future Enhancements

Potential future improvements include:

- Public deployment of the Streamlit application
- Additional neighborhood-level features
- School district feature integration
- SHAP-based model explainability
- Automated retraining pipelines
- Enhanced comparable-sale selection techniques
- Ensemble valuation models

---

## Internship Project

This project was completed as part of a Data Science internship with **IDX Exchange** and serves as an exploration of machine learning techniques for residential real estate valuation at scale.