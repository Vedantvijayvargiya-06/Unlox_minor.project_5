# 📞 Customer Churn Prediction – Boosting Algorithms

## 📌 Project Overview

This project focuses on building a **Customer Churn Prediction Model using Boosting Algorithms** on the Telco Customer Churn Dataset. The objective is to identify customers who are likely to discontinue their telecom services by analyzing customer demographics, account information, service subscriptions, and billing details.

The project implements and compares multiple machine-learning algorithms, including AdaBoost, Gradient Boosting, XGBoost, LightGBM, Logistic Regression, and Random Forest.

It uses Python libraries such as Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost, LightGBM, and SHAP for data preprocessing, exploratory data analysis, model training, hyperparameter tuning, business-cost optimization, and model explainability.

## 🎯 Project Objectives

- Understand and explore the Telco Customer Churn dataset.
- Perform data cleaning and preprocessing.
- Analyze customer demographics and subscription patterns.
- Investigate customer churn and retention trends.
- Perform exploratory data analysis and data visualization.
- Implement multiple boosting algorithms.
- Compare boosting models with Logistic Regression and Random Forest.
- Perform feature engineering to create additional predictive features.
- Handle class imbalance using appropriate techniques.
- Optimize model hyperparameters using RandomizedSearchCV.
- Evaluate model performance using ROC-AUC, PR-AUC, Precision, Recall, and F1-score.
- Optimize the classification threshold based on assumed business costs.
- Apply SHAP analysis to explain model predictions.
- Identify important factors influencing customer churn.

## 📂 Dataset Information

- **Dataset:** Telco Customer Churn
- **Source:** Kaggle (IBM Sample Dataset)
- **Total Records:** 7,043
- **Original Features:** 21
- **Features After Engineering:** 23
- **Target Variable:** Churn
- **Problem Type:** Binary Classification

The dataset contains customer information related to demographics, account details, service subscriptions, contract types, billing information, and payment methods.

The target variable `Churn` represents:

- **No:** Customer continues using the service.
- **Yes:** Customer has discontinued the service.

**Dataset Link:**  
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## 🛠️ Technologies & Libraries Used

| **Technology** | **Purpose** |
|---|---|
| Python | Programming Language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning and model evaluation |
| XGBoost | Gradient Boosting implementation |
| LightGBM | Efficient gradient boosting |
| SHAP | Model explainability |
| Google Colab / Jupyter Notebook | Development environment |

## 🔍 Project Workflow

1. **Data Loading:** Import the Telco Customer Churn dataset using Pandas.
2. **Data Understanding:** Examine dataset dimensions, columns, data types, and statistical summaries.
3. **Data Cleaning:** Convert TotalCharges into numeric format and handle missing values.
4. **Feature Engineering:** Create additional features such as NumAddOns, AvgMonthlySpend, and ChargeChangeRatio.
5. **Exploratory Data Analysis:** Analyze customer demographics, contract types, service subscriptions, and churn patterns.
6. **Data Preprocessing:** Apply one-hot encoding and appropriate scaling where required.
7. **Data Splitting:** Divide the dataset into 80% training and 20% testing using stratified sampling.
8. **Model Development:** Implement AdaBoost, Gradient Boosting, XGBoost, LightGBM, Logistic Regression, and Random Forest.
9. **Model Comparison:** Compare algorithms using 5-fold stratified cross-validation.
10. **Hyperparameter Tuning:** Optimize XGBoost and LightGBM using RandomizedSearchCV.
11. **Threshold Optimization:** Select a classification threshold using business-cost analysis.
12. **Model Evaluation:** Evaluate models using confusion matrix, ROC-AUC, PR-AUC, Precision, Recall, and F1-score.
13. **Model Explainability:** Apply SHAP to understand feature contributions.
14. **Insights & Conclusion:** Interpret model performance and identify important churn indicators.

## 📊 Analysis Performed

The project covers the following analysis:

- Customer Churn Distribution
- Contract Type Analysis
- Customer Tenure Distribution
- Monthly Charges Analysis
- Total Charges Analysis
- Internet Service Analysis
- Payment Method Analysis
- Tech Support Analysis
- Customer Demographics Analysis
- Correlation Matrix
- Churn Rate by Contract Type
- Churn Rate by Tenure Group
- Churn Rate by Internet Service
- Churn Rate by Payment Method
- Feature Engineering
- Cross-Validation Model Comparison
- ROC Curve Analysis
- Precision-Recall Curve
- Confusion Matrix Analysis
- Business-Cost Threshold Optimization
- SHAP Feature Importance Analysis

## 🤖 Machine Learning Algorithms Used

The project implements and compares the following algorithms:

| **Algorithm** | **Purpose** |
|---|---|
| AdaBoost | Boosting-based classification |
| Gradient Boosting | Sequential decision-tree boosting |
| XGBoost | Optimized gradient boosting |
| LightGBM | Efficient gradient boosting |
| Logistic Regression | Baseline classification model |
| Random Forest | Bagging-based ensemble comparison |

### Final Model: Tuned XGBoost

The final selected model is a tuned XGBoost classifier, selected based on its cross-validation ROC-AUC performance.

- Hyperparameter tuning using RandomizedSearchCV.
- 5-fold stratified cross-validation.
- Class imbalance handling using appropriate weighting.
- Feature preprocessing through Scikit-learn pipelines.
- Decision threshold optimization using out-of-fold predictions.

## 📈 Model Performance

The tuned XGBoost model achieved the following results on the unseen test dataset:

| **Evaluation Metric** | **Result** |
|---|---:|
| Accuracy | 74.5% |
| Precision | 51.2% |
| Recall | 81.0% |
| F1-Score | 62.7% |
| ROC-AUC | 84.6% |
| PR-AUC | 66.5% |

### Model Comparison

Performance comparison of different machine-learning algorithms on the test dataset:

| **Model** | **ROC-AUC** | **F1-Score** | **Recall** |
|---|---:|---:|---:|
| Tuned XGBoost | 0.846 | 0.627 | 0.810 |
| XGBoost | 0.843 | 0.623 | 0.794 |
| Gradient Boosting | 0.842 | 0.569 | 0.500 |
| Logistic Regression | 0.842 | 0.613 | 0.783 |
| AdaBoost | 0.840 | 0.566 | 0.508 |
| Random Forest | 0.839 | 0.624 | 0.676 |
| LightGBM | 0.839 | 0.626 | 0.773 |

Tuned XGBoost achieved the highest test ROC-AUC and PR-AUC among the evaluated models.

## 💡 Key Insights

Some important observations from the analysis:

- Approximately 26.5% of customers discontinue their telecom services.
- Month-to-month contract customers have a significantly higher churn rate (42.7%) compared with one-year (11.3%) and two-year contract customers (2.8%).
- Customer churn is concentrated during the first year of service, with a churn rate of approximately 47.4% for customers with 0–12 months of tenure.
- Fibre-optic internet customers show a higher churn rate (41.9%) compared with DSL customers (19.0%).
- Customers using electronic-check payment methods have a churn rate of approximately 45.3%.
- Customers without technical support show higher churn rates than customers with technical support.
- Contract type and tenure are among the strongest indicators of customer churn.
- The tuned XGBoost model achieves approximately 81% recall, identifying around 8 out of 10 actual churners.
- SHAP analysis confirms the importance of contract type, tenure, internet service, and payment method in model predictions.

## 💼 Business-Cost Threshold Optimization

An additional feature of this project is business-cost-based decision threshold optimization.

Instead of relying only on the default classification threshold of 0.50, the project selects an optimized threshold using assumed business costs.

**Assumed costs:**
- Contacting a customer with a retention offer: 100 cost units.
- Losing an uncontacted customer who churns: 500 cost units.

The selected threshold was **0.39**, calculated using out-of-fold training predictions.

### Cost Comparison

| **Strategy** | **Total Business Cost** |
|---|---:|
| Contact Nobody | 187,000 |
| Contact Everybody | 140,900 |
| Model at 0.50 Threshold | 94,700 |
| Model at 0.39 Threshold | 93,600 |

Using the optimized threshold reduces the assumed business cost by approximately 50% compared with contacting nobody.

*Note: These costs are illustrative assumptions, not actual telecom business costs.*

## 🔑 Model Explainability using SHAP

SHAP (SHapley Additive exPlanations) is used to understand how individual features contribute to model predictions.

Important features identified include:

- Month-to-month Contract
- Customer Tenure
- Fibre-optic Internet Service
- Two-year Contract
- Electronic-check Payment Method
- Online Security
- Technical Support

SHAP analysis helps explain which customer characteristics increase or decrease the predicted churn risk.

## 📁 Project Structure

```text
Customer-Churn-Prediction-Boosting/
│
├── AIML_Minor_Project_Boosting.ipynb
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
└── README.md
```

*Note: Update the filenames above if your repository uses different names.*

## ⚙️ How to Run This Project

**Step 1: Clone the repository**

```bash
git clone YOUR_REPOSITORY_URL
```

**Step 2: Navigate to the project folder**

```bash
cd Customer-Churn-Prediction-Boosting
```

**Step 3: Install the required libraries**

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm shap
```

**Step 4: Open Jupyter Notebook**

```bash
jupyter notebook
```

Alternatively, upload the notebook to Google Colab and execute the cells.

**Step 5:** Open `AIML_Minor_Project_Boosting.ipynb` and run the cells to explore the analysis, train the boosting models, optimize the classification threshold, and evaluate model performance.

The notebook uses the Telco Customer Churn dataset. Make sure the dataset is available at the path specified in the notebook.

## ⚠️ Limitations

- The dataset represents a single telecom operator.
- The dataset contains a moderate class imbalance.
- The test dataset contains only 1,409 customers.
- Differences between model performance scores are relatively small.
- Business-cost values are illustrative assumptions.
- The assumption that every contacted churner is retained is a simplification.
- SHAP explains model predictions, not actual causes of customer churn.
- The dataset does not contain detailed customer usage, complaints, or network-quality information.

## 🔮 Future Scope

- Implement CatBoost and stacking ensemble models.
- Apply advanced hyperparameter optimization techniques.
- Perform probability calibration.
- Develop time-based churn prediction using survival analysis.
- Integrate customer usage and complaint information.
- Perform A/B testing of customer retention strategies.
- Build a web-based customer churn prediction application.
- Deploy the model as a scheduled prediction pipeline.
- Implement model drift monitoring.

## 👨‍💻 Author

**Vedant Vijay**

- GitHub: [Vedantvijayvargiya-06](https://github.com/Vedantvijayvargiya-06)
- LinkedIn: [Vedant Vijay](https://www.linkedin.com/in/vedant-vijay/)

## 🎓 Project Information

**Project Type:** AIML Minor Project – Boosting  
**Student:** Vedant Vijay  
**Organization:** Unlox Academy  
**Domain:** Artificial Intelligence & Machine Learning  
**Algorithm:** Boosting (Tuned XGBoost)  
**Project Date:** 12 October 2026

---

⭐ If you find this project useful, consider giving this repository a star!

**Built with Python, Machine Learning, and Data-Driven Insights.**
