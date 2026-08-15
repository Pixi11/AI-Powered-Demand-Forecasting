# AI-Powered Demand Forecasting & Inventory Optimization

An end-to-end retail demand forecasting system that uses historical sales, time-series patterns, pricing signals, and calendar information to estimate future product demand.

The project combines data preprocessing, feature engineering, XGBoost modeling, model evaluation, and a Streamlit interface into one complete workflow.

---

## 📌 Project Overview

Accurately forecasting product demand can help retailers make better inventory decisions, reduce stockouts, and avoid unnecessary overstocking.

This project builds a machine learning pipeline that predicts daily product-level demand using historical retail data.

### What this project includes

- Data cleaning and preprocessing
- Integration of multiple retail data sources
- Time-series feature engineering
- Lag features
- Rolling statistics
- Price-based features
- Categorical encoding
- XGBoost regression
- Baseline model comparison
- Model evaluation
- Streamlit application

---

## 🎯 Business Problem

Retail demand can vary significantly across:

- Products
- Stores
- Locations
- Days of the week
- Seasonal periods
- Pricing changes
- Promotional and event periods

A simple previous-day demand prediction can provide a useful baseline, but it does not capture all of these relationships.

The objective of this project is to build a machine learning model that uses historical demand, time-series patterns, pricing information, and calendar signals to improve demand prediction.

---

## 💡 Solution

The project follows this workflow:

Raw Retail Data  
↓  
Data Cleaning & Integration  
↓  
Feature Engineering  
↓  
Time-Series Features  
↓  
Categorical Encoding  
↓  
Chronological Train/Test Split  
↓  
Baseline Model  
↓  
XGBoost Regression  
↓  
Model Evaluation  
↓  
Saved Model  
↓  
Streamlit Application  
↓  
Demand Forecast

---

## 📊 Dataset

The original project was developed using retail sales data containing product, store, calendar, event, SNAP, and pricing information.

The complete original dataset is not included in this repository because of its large size.

Instead, a smaller prepared dataset is included for testing the application:

`data/processed/Sample_dataset.csv`

This allows the project to be cloned and tested without requiring the complete original dataset.

### Main Variables

| Feature | Description |
|---|---|
| `item_id` | Product identifier |
| `dept_id` | Department identifier |
| `cat_id` | Product category |
| `store_id` | Store identifier |
| `state_id` | State identifier |
| `sales` | Daily unit demand |
| `date` | Observation date |
| `sell_price` | Product selling price |
| `event_name_1` | Primary event |
| `event_type_1` | Primary event type |
| `event_name_2` | Secondary event |
| `event_type_2` | Secondary event type |
| `snap_CA` | SNAP indicator for California |
| `snap_TX` | SNAP indicator for Texas |
| `snap_WI` | SNAP indicator for Wisconsin |

---

## ⚙️ Feature Engineering

The project uses time-series and business-related features to capture demand patterns.

### Calendar Features

- Day
- Week
- Month
- Quarter
- Year
- Weekday
- Weekend indicator

### Lag Features

Historical demand was used to create:

- `lag_1`
- `lag_7`
- `lag_14`
- `lag_28`

These represent demand from the previous day, previous week, 14 days earlier, and 28 days earlier.

### Rolling Features

Rolling statistics were calculated over historical observations:

- `rolling_mean_7`
- `rolling_mean_14`
- `rolling_mean_28`
- `rolling_std_7`
- `rolling_std_14`
- `rolling_std_28`

These features help capture recent demand levels and demand variability.

### Price Features

Additional pricing signals were created:

- `price_change`
- `price_lag_1`

These capture recent pricing movement and previous-day price information.

---

## 🤖 Model

### Baseline Model

The baseline uses the previous day's demand as the prediction.

**Prediction = Previous Day Sales**

| Metric | Baseline |
|---|---:|
| MAE | 5.59 |
| RMSE | 9.90 |

### XGBoost Model

An XGBoost regression model was trained using the engineered features.

Final test performance:

| Metric | XGBoost |
|---|---:|
| MAE | 4.42 |
| RMSE | 7.46 |

### Model Improvement

Compared with the previous-day baseline:

- **MAE improved by approximately 21%**
- **RMSE improved by approximately 25%**

This demonstrates that the engineered features and XGBoost model provide a meaningful improvement over the simple previous-day baseline.

> **Note:** This is a portfolio/academic project and the model has not been validated for production inventory decisions.

---

## 📈 Model Evaluation

The model was evaluated using a chronological 20% holdout set rather than a random train/test split.

This approach is more appropriate for time-series forecasting because future observations should not be used to train the model before evaluating predictions on later observations.

### MAE — Mean Absolute Error

MAE measures the average absolute difference between actual and predicted demand.

### RMSE — Root Mean Squared Error

RMSE penalizes larger prediction errors more heavily than MAE.

Both metrics are reported because the dataset contains many low-demand observations as well as occasional high-demand observations.

---

## 🖥️ Streamlit Application

The project includes an interactive Streamlit application for demand forecasting.

The application allows users to:

1. Load the prepared sample dataset
2. Upload a compatible prepared CSV
3. Select a product
4. Select a store
5. Select a historical date
6. View recent sales history
7. Generate a demand forecast
8. View forecast results
9. Review supporting demand statistics

The interface also provides visualizations of historical demand and forecast results.

---

## 📁 Project Structure

```text
AI-Powered-Demand-Forecasting/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── processed/
│       └── Sample_dataset.csv
│
├── models/
│   ├── label_encoders.pkl
│   └── xgboost_sales_forecasting.pkl
│
├── notebooks/
│   ├── 01_Data_Preprocessing_Feature_Engineering.ipynb
│   ├── 02_Model_Training_and_Evaluation.ipynb
│   └── 03_Model_Optimization_Deployment.ipynb
│
└── src/
    ├── __init__.py
    ├── predict.py
    └── preprocessing.py

---   

## 🚀 Installation

### Clone the Repository

    git clone https://github.com/Pixi11/AI-Powered-Demand-Forecasting.git
    cd AI-Powered-Demand-Forecasting

### Create a Virtual Environment

For Windows:

    python -m venv .venv

### Activate the Virtual Environment

    .venv\Scripts\activate

### Install Dependencies

    pip install -r requirements.txt

---

## ▶️ Run the Application

Start the Streamlit application:

    streamlit run app.py

The application will open in your browser.

---

## 📂 Using Your Own Data

The application supports uploading a prepared CSV containing the required model features.

For immediate testing, use:

`data/processed/Sample_dataset.csv`

The uploaded dataset should follow the structure expected by the forecasting pipeline.

---

## ⚠️ Limitations

- Demand is highly skewed, with many low or zero-demand observations.
- Model performance can vary significantly between products and stores.
- The included sample dataset is intended for demonstration and testing.
- The model has not been validated against real-world inventory costs.
- Forecast accuracy alone does not determine an optimal inventory policy.
- Production deployment would require monitoring and periodic retraining.
- The current project focuses primarily on demand forecasting rather than a complete inventory optimization system.

---

## 🔮 Future Improvements

- Hyperparameter optimization
- Product/store-specific models
- Additional holiday and promotional features
- WAPE and sMAPE evaluation
- Prediction intervals
- Multi-step forecasting
- Automated model retraining
- Forecast uncertainty estimation
- Safety stock calculation
- Reorder point optimization
- Inventory optimization
- Production API deployment

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Joblib
- Jupyter Notebook
- Git
- GitHub

---

## 👨‍💻 Author

**Piyush Kishor Singh**

Data Analytics & Data Science Enthusiast

GitHub: https://github.com/Pixi11

---

## 📌 Disclaimer

This project is intended for educational and portfolio purposes.

Forecast results should not be used directly for real-world inventory decisions without additional business validation, monitoring, and testing.