# FUTURE_ML_03 - Customer Churn Prediction

## 📌 Project Overview

This project focuses on predicting whether a customer is likely to churn using machine learning.

Customer churn prediction helps businesses identify customers who may leave their service and take preventive actions to improve customer retention.

---

## 🎯 Objective

The main objective of this project is to:

- Analyze customer information
- Preprocess the customer churn dataset
- Train machine learning classification models
- Predict customer churn
- Compare model performance
- Select the best-performing model
- Save the trained model for future predictions

---

## 📊 Dataset

The dataset contains **1000 customer records** and **12 columns**.

### Features

- `customer_id`
- `gender`
- `age`
- `tenure`
- `monthly_charges`
- `total_charges`
- `contract_type`
- `internet_service`
- `tech_support`
- `online_security`
- `payment_method`
- `churn`

### Target Variable

`churn`

The target contains two classes:

- `Yes` → Customer churned
- `No` → Customer did not churn

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

---

## 🤖 Machine Learning Models

The following classification models were used:

1. Logistic Regression
2. Random Forest

The models were trained and evaluated using classification accuracy and confusion matrices.

---

## 📈 Model Performance

The best-performing model was:

**Logistic Regression**

**Accuracy: 64%**

Therefore, Logistic Regression was selected as the final churn prediction model.

---

## 🔍 Confusion Matrix

The confusion matrix was generated to evaluate the classification performance of the model.

The project also contains a separate Random Forest confusion matrix for comparison.

---

## 💾 Saved Model

The trained Logistic Regression model was saved using Joblib:

```text
outputs/logistic_regression_churn_model.pkl
