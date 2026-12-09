# 🍔 Food Delivery Time Prediction Using Machine Learning

A Machine Learning regression project that predicts food delivery time in minutes based on delivery distance, traffic conditions, weather, delivery partner details, vehicle condition, and other operational factors.

The project compares Linear Regression and Random Forest Regressor to identify the most effective model for estimating food delivery duration.

## 📌 Project Overview

Food delivery time depends on several factors, including geographical distance, traffic density, weather conditions, vehicle type, and delivery partner ratings.

This project uses historical food delivery data to develop a machine learning model that estimates how long an order will take to reach the customer.

**Best Performing Model:** Random Forest Regressor

**Model Performance:** R² Score of 0.81

## 🎯 Objectives

- Analyze and understand food delivery data.
- Clean missing, incorrect, and invalid dataset values.
- Perform Exploratory Data Analysis (EDA).
- Calculate delivery distance using the Haversine formula.
- Engineer meaningful features for model training.
- Train Linear Regression and Random Forest models.
- Compare model performance using evaluation metrics.
- Predict delivery time for new food orders.
- Identify the most influential factors affecting delivery time.

## 📂 Dataset Information

| Attribute | Details |
|---|---|
| Dataset | Zomato Food Delivery Dataset |
| Total Records | 45,584 |
| Original Features | 20 |
| Selected Features | 12 |
| Final Model Inputs | 29 (after encoding) |
| Target Variable | Time_taken (min) |
| Problem Type | Supervised Learning |
| ML Task | Regression |

**Important dataset features:**

- Delivery Person Age
- Delivery Person Ratings
- Restaurant Latitude and Longitude
- Delivery Location Latitude and Longitude
- Weather Conditions
- Road Traffic Density
- Vehicle Condition
- Type of Order
- Type of Vehicle
- Multiple Deliveries
- Festival
- City
- Order Time

## 🛠️ Technologies Used

- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## ⚙️ Project Workflow

1. **Data Collection:** Load the Zomato food delivery dataset.
2. **Data Exploration:** Examine dataset structure, data types, missing values, and statistical information.
3. **Data Cleaning:** Handle missing values, invalid ratings, and incorrect GPS coordinates.
4. **Feature Engineering:** Calculate restaurant-to-customer distance using the Haversine formula and extract order hour.
5. **Exploratory Data Analysis:** Analyze relationships between delivery time, distance, traffic, weather, and vehicle conditions.
6. **Data Preprocessing:** Apply median imputation, most-frequent imputation, feature scaling, and one-hot encoding.
7. **Model Training:** Train Linear Regression and Random Forest Regressor.
8. **Model Evaluation:** Compare models using MAE, RMSE, and R² Score.
9. **Feature Importance:** Identify the factors that influence delivery duration.
10. **Prediction:** Estimate delivery time for new food orders.

## 🤖 Machine Learning Models

### 1. Linear Regression

Used as a baseline regression model to understand the relationship between input features and delivery time.

### 2. Random Forest Regressor

An ensemble learning algorithm that combines multiple decision trees to capture complex and non-linear relationships.

Model parameters:
- Number of estimators: 200
- Minimum samples per leaf: 2
- Random state: 42
- Maximum depth: None

## 📊 Model Performance

The models were evaluated using an 80:20 train-test split.

| Evaluation Metric | Linear Regression | Random Forest |
|---|---:|---:|
| MAE | 4.83 min | **3.26 min** |
| RMSE | 6.09 min | **4.14 min** |
| R² Score | 0.58 | **0.81** |

### Random Forest Performance

- MAE: 3.26 minutes
- RMSE: 4.14 minutes
- R² Score: 0.81
- Approximate accuracy: 87.6%
- Predictions within 5 minutes: 79.2%
- Predictions within 10 minutes: 97.9%

**Result:** Random Forest Regressor performs better than Linear Regression and is selected as the final prediction model.

*Note: The approximate accuracy percentage is calculated using the MAE relative to the mean actual delivery time. It is not classification accuracy.*

## 📈 Exploratory Data Analysis

The project includes visualizations such as:

- Missing values heatmap
- Food delivery time distribution
- Delivery distance distribution
- Traffic density vs delivery time
- Weather conditions vs delivery time
- Vehicle type vs delivery time
- Distance vs delivery time
- Model performance comparison
- Actual vs predicted delivery time
- Top 15 feature importance visualization

## 🔍 Important Features Affecting Delivery Time

The Random Forest feature importance analysis identified these influential factors:

1. Delivery Person Ratings
2. Distance (km)
3. Multiple Deliveries
4. Road Traffic Density
5. Delivery Person Age
6. Vehicle Condition
7. Weather Conditions

Traffic and distance are important operational factors when estimating delivery duration.

## 🚀 Example Prediction

The trained model accepts 12 input features to estimate delivery duration.

**Example Input:**

| Parameter | Value |
|---|---|
| Delivery Person Age | 25 |
| Rating | 4.7 |
| Distance | 5.5 km |
| Weather | Sunny |
| Traffic | Medium |
| Vehicle Condition | 2 |
| Order Type | Snack |
| Vehicle Type | Motorcycle |
| Multiple Deliveries | 1 |
| Festival | No |
| City | Metropolitian |
| Order Hour | 14 |

**Expected Output:** Approximately 14.4 minutes.

The notebook also contains a reusable `predict_delivery_time()` function for making predictions on new orders.

## 💻 How to Run the Project

### Option 1: Google Colab (Recommended)

1. Download or clone this repository.
2. Open Google Colab.
3. Upload `ML project file.ipynb`.
4. Upload `zomato_dataset.csv` to the Colab session.
5. Install the required libraries:

```python
!pip install pandas numpy matplotlib seaborn scikit-learn
```

6. Execute the notebook cells sequentially.
7. Explore the visualizations, model evaluation, feature importance, and predictions.

### Option 2: Run Locally

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project folder:

```bash
cd food-delivery-time-prediction
```

Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the notebook and execute the cells.

## 📁 Project Structure

```text
Food-Delivery-Time-Prediction/
│
├── ML project file.ipynb
├── zomato_dataset.csv
├── ML project report.pdf
├── README.md
│
└── requirements.txt
```

*The dataset should be included only if its redistribution is permitted.*

## ⚠️ Limitations

- Some restaurant and delivery GPS coordinates are invalid or missing.
- The dataset represents a single snapshot of delivery records.
- Only one train-test split was used.
- Hyperparameter tuning and cross-validation have not been performed.
- Haversine distance measures straight-line distance rather than actual road distance.
- Unseen categorical values may not be handled accurately.

## 🔮 Future Improvements

- Develop an interactive web dashboard for delivery time prediction.
- Integrate real-time traffic and weather information.
- Use actual road-network distances.
- Experiment with XGBoost, LightGBM, and Gradient Boosting.
- Apply cross-validation and hyperparameter tuning.
- Deploy the trained model using Flask, FastAPI, or Streamlit.

## 🏁 Conclusion

This project demonstrates how machine learning can be used to estimate food delivery duration using historical delivery data.

The Random Forest Regressor achieved an MAE of 3.26 minutes and an R² Score of 0.81, outperforming the Linear Regression baseline.

The project provides a foundation for building intelligent food delivery estimation systems that can help improve delivery planning and customer experience.

---

**Project Name:** Food Delivery Time Prediction Using Machine Learning

**Domain:** Machine Learning | Data Science | Predictive Analytics

**Developed using:** Python and Scikit-learn
