# Credit Card Fraud Detection: Data Science & Power BI Analytics

## 1. Project Overview

Credit card fraud is a significant challenge for financial institutions, payment processors, and consumers. Detecting fraudulent transactions accurately is difficult because fraudulent activity represents only a very small proportion of overall transaction activity.

This project explores the application of data science and machine learning techniques to credit card fraud detection. It combines exploratory data analysis (EDA), data preprocessing, machine learning model development, model evaluation, and interactive business intelligence reporting using Microsoft Power BI.

The primary objective is to identify patterns associated with fraudulent transactions, evaluate different classification algorithms, and communicate the findings through interactive dashboards.

The project also investigates the challenges associated with highly imbalanced classification datasets, where accuracy alone is not a reliable measure of model performance.

## 2. Business Problem

Financial institutions process large volumes of credit card transactions, making manual fraud identification impractical.

An effective fraud detection system must distinguish between legitimate and fraudulent transactions while balancing two competing objectives:

- **Minimizing false positives:** Avoid incorrectly flagging legitimate transactions, which can inconvenience customers and create unnecessary operational costs.
- **Minimizing false negatives:** Detect as many fraudulent transactions as possible to reduce financial losses.

This project addresses the problem as a binary classification task:

- `0`: Legitimate transaction
- `1`: Fraudulent transaction

The main analytical challenge is the severe imbalance between the two classes.

## 3. Dataset Description

The project uses the Credit Card Fraud Detection dataset available on Kaggle.

**Dataset source:** [Credit Card Fraud Detection — Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The dataset contains transactions made by European cardholders over a two-day period in September 2013.

### Dataset characteristics

| Attribute | Description |
|---|---|
| Total transactions | 284,807 |
| Legitimate transactions | 284,315 |
| Fraudulent transactions | 492 |
| Total features | 30 |
| Target variable | Class |
| Missing values | None |
| Fraud proportion | Approximately 0.17% |

### Feature description

The dataset contains 31 columns:

- **Time:** Seconds elapsed between each transaction and the first transaction in the dataset.
- **Amount:** Transaction amount. The dataset does not explicitly establish a currency in the provided data.
- **V1–V28:** Numerical features produced through Principal Component Analysis (PCA) to protect sensitive transaction information.
- **Class:** Binary target variable indicating whether a transaction is legitimate or fraudulent.

Because the original transaction features were transformed through PCA, the individual V1–V28 variables do not have directly interpretable real-world meanings.

## 4. Exploratory Data Analysis (EDA)

Exploratory data analysis was performed to understand the dataset, identify patterns, and investigate differences between fraudulent and legitimate transactions.

### 4.1 Class distribution

The dataset is highly imbalanced:

- Legitimate transactions account for approximately 99.83% of observations.
- Fraudulent transactions account for approximately 0.17%.

This imbalance makes accuracy potentially misleading. A model could achieve very high accuracy by predicting almost every transaction as legitimate while failing to identify fraud.

Consequently, the project prioritizes precision, recall, F1-score, and Average Precision when evaluating model performance.

### 4.2 Transaction amount analysis

The analysis revealed differences between legitimate and fraudulent transaction amounts.

| Statistic | Legitimate | Fraudulent |
|---|---:|---:|
| Mean amount | 88.29 | 122.21 |
| Median amount | 22.00 | 9.25 |
| Maximum amount | 25,691.16 | 2,125.87 |

The fraudulent transaction mean is considerably higher than its median. This indicates that some relatively large fraudulent transactions influence the average.

The analysis also identified potentially extreme fraudulent transaction amounts. These observations were retained rather than automatically removed, since unusually large transactions may represent important fraud cases.

### 4.3 Temporal analysis

The `Time` variable was converted into elapsed-hour categories to investigate transaction activity over the observation period.

The analysis examined:

- Transaction volumes across elapsed hours.
- Fraudulent transaction counts across elapsed hours.
- Fraud rates across elapsed hours.

An important distinction was maintained between fraud volume and fraud rate. A high number of fraudulent transactions does not necessarily indicate a high fraud rate, since the total transaction volume can vary between hours.

### 4.4 Transaction amount categories

Transactions were grouped into four categories:

- Small: Amount ≤ 50
- Medium: Amount > 50 and ≤ 200
- Large: Amount > 200 and ≤ 1,000
- Extra Large: Amount > 1,000

The analysis showed that fraud rates were not strictly proportional to transaction size. The larger categories displayed higher observed fraud rates, although the Extra Large category contained relatively few fraudulent observations.

This highlights the importance of considering sample size when interpreting fraud rates.

### 4.5 Feature relationships

Correlation analysis was performed to investigate relationships between the PCA-transformed features and the target variable.

Notable observations included:

- V17 displayed a relatively strong negative association with the target variable.
- V11 displayed a positive association with the target variable.
- V14 and V12 also showed meaningful relationships with the target.

These relationships are statistical associations and should not be interpreted as causal explanations of fraudulent behaviour.

## 5. Data Preprocessing and Preparation

The dataset was examined for missing values and prepared for machine learning.

Key considerations included:

- Preserving the target variable separately from the predictive features.
- Maintaining the distinction between legitimate and fraudulent transactions.
- Using stratified splitting to preserve class proportions.
- Applying scaling where required by algorithms sensitive to feature magnitude.
- Avoiding data leakage by fitting preprocessing transformations on training data rather than the test data.
- Using stratified cross-validation to maintain the class distribution across validation folds.

Different algorithms require different preprocessing approaches. For example, distance-based models such as K-Nearest Neighbours and scale-sensitive models such as Support Vector Machines benefit from feature scaling.

## 6. Machine Learning Models

Seven classification algorithms were investigated:

1. Logistic Regression
2. Random Forest
3. K-Nearest Neighbours (KNN)
4. Support Vector Machine (SVM)
5. Decision Tree
6. Gradient Boosting
7. XGBoost

The models were evaluated using a consistent five-fold stratified cross-validation approach.

### 6.1 Evaluation metrics

Due to the severe class imbalance, multiple evaluation metrics were considered.

**Precision**

Measures the proportion of transactions predicted as fraudulent that were actually fraudulent.

Higher precision means fewer legitimate transactions are incorrectly flagged.

**Recall**

Measures the proportion of actual fraudulent transactions correctly identified by the model.

Higher recall means fewer fraudulent transactions are missed.

**F1-score**

The harmonic mean of precision and recall. It provides a balanced measure when both false positives and false negatives matter.

**Average Precision (AP)**

Summarizes performance across different classification thresholds using the precision-recall curve. It is particularly useful for evaluating models on imbalanced classification problems.

Accuracy was also monitored, but it was not treated as the primary model-selection metric.

## 7. Model Evaluation Results

The following table presents the mean results from five-fold stratified cross-validation using the baseline model configurations.

| Model | Accuracy | Precision | Recall | F1-score | AP |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 97.32% | 5.55% | 90.16% | 10.45% | 74.69% |
| Random Forest | 99.94% | 90.25% | 76.19% | 82.57% | 82.82% |
| KNN | 99.94% | 89.20% | 72.70% | 80.04% | 76.75% |
| SVM | 99.71% | 34.22% | 66.98% | 44.94% | 40.58% |
| Decision Tree | 99.90% | 71.14% | 74.92% | 72.86% | 53.34% |
| Gradient Boosting | 99.87% | 63.96% | 39.37% | 41.81% | 29.00% |
| XGBoost | 99.94% | 90.48% | 75.24% | 82.05% | 82.08% |

*Note: Values represent mean cross-validation scores and are not results from a completed hyperparameter-tuning exercise or an untouched final holdout evaluation.*

### 7.1 Model comparison and selection

Random Forest achieved the highest F1-score of 82.57% and the highest Average Precision of 82.82%.

XGBoost achieved the highest precision at 90.48%, narrowly outperforming Random Forest at 90.25%.

Random Forest also achieved slightly higher recall than XGBoost:

- Random Forest: 76.19%
- XGBoost: 75.24%

Based on the mean five-fold cross-validation results, Random Forest was selected as the strongest overall baseline model.

However, XGBoost remains a competitive alternative. The final choice of a production fraud detection model would also depend on the operational cost of false positives and false negatives, threshold selection, and further validation.

## 8. Feature Importance Analysis

Feature importance was examined to understand which PCA-transformed variables contributed most to the predictions of different tree-based models.

Some notable findings included:

| Model | Important features |
|---|---|
| Random Forest | V17, V14, V12 |
| Decision Tree | V17, V14, V12, V10 |
| XGBoost | V14, V10, V12, V17 |

The importance rankings varied between algorithms.

V17 was particularly prominent in the Random Forest and Decision Tree models, while V14 was the leading feature in the XGBoost model.

Feature importance represents relative contribution within a particular model. It does not establish causation or indicate the percentage of fraudulent transactions explained by a feature.

Because the variables were anonymized through PCA, their individual real-world interpretations remain limited.

## 9. Power BI Dashboards

Microsoft Power BI was used to transform the analytical findings into interactive visual reports.

Two dashboards were developed.

### Dashboard 1: Fraud Overview

The first dashboard provides a high-level overview of transaction activity and fraud distribution.

Key visualizations include:

- Total transaction count.
- Total fraudulent transactions.
- Legitimate transaction count.
- Overall fraud rate.
- Total and average transaction amounts.
- Average fraudulent transaction amount.
- Fraudulent versus legitimate transaction distribution.
- Average, median, and total transaction amounts by transaction class.
- Transaction volume by elapsed hour.
- Fraud rate by elapsed hour.
- Transaction counts by amount category.

The dashboard is designed to provide a quick understanding of the scale of the fraud detection problem.

<img width="667" height="377" alt="Transaction Activity and Fraud Distribution Report" src="https://github.com/user-attachments/assets/2e1d0a7d-97e8-43fe-95fa-be0d52156ced" />


### Dashboard 2: Fraud Analysis

The second dashboard focuses on deeper fraud patterns and model evaluation.

Key visualizations include:

- Total fraudulent transactions.
- Average fraudulent transaction amount.
- Median fraudulent transaction amount.
- Maximum fraudulent transaction amount.
- Distribution of fraudulent transaction amounts.
- Fraudulent transaction counts by elapsed hour.
- Fraud rate by elapsed hour.
- Fraud rate by transaction amount category.
- Average V14, V17, and V12 values by transaction type.
- Machine learning model comparison using Precision, Recall, F1-score, and Average Precision.

Together, the dashboards connect exploratory analysis with machine learning results and provide a more accessible way to communicate the findings.

<img width="683" height="382" alt="Fraud Analysis and Transaction Patterns" src="https://github.com/user-attachments/assets/bbca4ca6-2dca-4d95-83d2-53756f0dac4b" />


## 10. Key Findings

The project produced several important findings:

1. Credit card fraud is a highly imbalanced classification problem, with fraudulent transactions representing approximately 0.17% of the dataset.
2. Accuracy alone is insufficient for evaluating fraud detection models.
3. Fraudulent transaction amounts show a considerable difference between their mean and median, suggesting that a small number of larger observations influence the average.
4. Fraud activity varies across elapsed hours, and fraud rates provide additional information beyond raw fraud counts.
5. Fraud rates vary across transaction amount categories, but the observed differences should be interpreted with consideration for sample sizes.
6. PCA-transformed features such as V14, V17, and V12 were important across multiple tree-based models.
7. Random Forest achieved the strongest overall baseline performance based on F1-score and Average Precision.
8. XGBoost provided a competitive alternative with marginally higher precision.

## 11. Limitations and Future Improvements

Although the project provides useful analytical insights, several limitations should be acknowledged.

### Dataset limitations

- The dataset represents transactions from a limited observation period.
- The PCA-transformed features have limited direct interpretability.
- The dataset does not provide customer or cardholder identifiers, preventing customer-level behavioural analysis.
- The currency associated with the transaction amounts is not explicitly specified in the provided dataset.

### Model limitations

- The reported model results are baseline five-fold cross-validation results.
- Hyperparameter tuning was explored but not completed as a full optimization exercise.
- An untouched final holdout evaluation has not yet been reported.
- The model comparison does not establish production readiness.
- Further threshold optimization and operational cost analysis would be required before deployment.

### Potential future improvements

- Complete computationally efficient hyperparameter optimization.
- Evaluate the selected model on an untouched holdout dataset.
- Investigate threshold optimization based on the relative costs of false positives and false negatives.
- Explore additional imbalance-handling techniques.
- Apply explainability techniques such as SHAP to investigate individual predictions.
- Evaluate model stability and potential data drift.
- Develop a deployment pipeline for real-time fraud detection.

## 12. Tools and Technologies

The project uses the following tools and technologies:

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Jupyter Notebook
- Microsoft Power BI
- DAX
- Git and GitHub

## 13. Repository Structure

The repository is organized to separate data analysis, machine learning work, and business intelligence reporting.

A suggested structure is:

```text
credit-card-fraud-detection/
│
├── data/
│   └── README.md
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_model_evaluation.ipynb
│
├── powerbi/
│   ├── fraud_detection_dashboard.pbix
│   └── screenshots/
│       ├── fraud_overview.png
│       └── fraud_analysis.png
│
├── results/
│   ├── model_comparison.csv
│   └── feature_importance.csv
│
├── requirements.txt
│
└── README.md
```

*The filenames above are suggested examples. Update the structure to reflect the actual files in the repository.*

## 14. How to Run the Project

### Prerequisites

Install Python and the required libraries.

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter
```

### Steps

1. Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

2. Navigate into the project directory:

```bash
cd credit-card-fraud-detection
```

3. Download the dataset from Kaggle and place `creditcard.csv` in the appropriate data directory.

4. Launch Jupyter Notebook:

```bash
jupyter notebook
```

5. Run the notebooks in the appropriate order, beginning with exploratory data analysis and preprocessing.

6. Open the Power BI report using Microsoft Power BI Desktop.

## 15. Conclusion

This project demonstrates an end-to-end data science workflow applied to credit card fraud detection.

It combines exploratory data analysis, data preparation, machine learning classification, model evaluation, feature importance analysis, and interactive Power BI reporting.

The findings highlight the importance of selecting appropriate evaluation metrics when working with highly imbalanced datasets. Random Forest achieved the strongest overall baseline results, while XGBoost demonstrated competitive performance.

Beyond model development, the project emphasizes the importance of communicating analytical findings through clear visualizations and interpreting model results within their limitations.

The overall objective is not simply to build a classifier, but to demonstrate how data science can be used to investigate a real-world business problem, evaluate possible solutions, and communicate evidence-based findings.
