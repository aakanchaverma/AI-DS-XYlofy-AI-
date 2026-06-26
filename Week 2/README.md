# Employee Attrition Prediction using Machine Learning

## Project Overview

Employee attrition is one of the biggest challenges faced by organizations as it directly impacts productivity, recruitment costs, employee morale, and business continuity. This project develops a Machine Learning-based employee attrition prediction system capable of identifying employees who are more likely to leave the organization using historical HR data.

The project follows a complete data science workflow including data preprocessing, exploratory data analysis, feature engineering, model development, hyperparameter tuning, model evaluation, and business recommendations.

---

## Problem Statement

Human Resource departments often struggle to identify employees who are likely to resign before it happens. Early prediction enables organizations to implement targeted retention strategies, reducing recruitment costs and improving employee satisfaction.

This project aims to predict employee attrition using employee demographic, financial, and workplace-related information.

---

## Dataset

**Dataset Name:** IBM HR Analytics Employee Attrition Dataset

**Source:** Kaggle

**Records:** 1470 Employees

**Target Variable:** Attrition (Yes / No)

---

## Project Workflow

```
Dataset Collection
        │
        ▼
Data Exploration
        │
        ▼
Data Cleaning & Preprocessing
        │
        ▼
Exploratory Data Analysis
        │
        ▼
Feature Engineering
        │
        ▼
Train-Test Split
        │
        ▼
Baseline Model Development
        │
        ▼
SMOTE for Class Balancing
        │
        ▼
Hyperparameter Tuning
        │
        ▼
Model Evaluation
        │
        ▼
Business Insights
        │
        ▼
HR Recommendations
```

---

## Technologies Used

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn

---

## Machine Learning Models

- Logistic Regression
- Random Forest Classifier
- Gradient Boosting Classifier

### Model Improvements

- Feature Scaling
- One-Hot Encoding
- Class Weight Balancing
- SMOTE Oversampling
- Hyperparameter Tuning using RandomizedSearchCV

---

## Final Model

**Tuned Random Forest Classifier**

### Performance

| Metric | Score |
|----------|-------|
| Accuracy | 82.31% |
| Precision | 45.28% |
| Recall | 51.06% |
| F1 Score | 48.00% |
| ROC-AUC | 77.60% |

The Tuned Random Forest model was selected because it achieved the highest balance between Precision and Recall while maintaining competitive overall performance.

---

## Key Business Insights

- Sales recorded the highest employee attrition among all departments.
- Sales Representatives experienced the highest employee turnover.
- Employees with lower monthly income were more likely to leave.
- Overtime emerged as one of the strongest indicators of employee attrition.
- Employees in the first few years of employment showed significantly higher resignation rates.

---

## HR Recommendations

- Focus employee retention initiatives on Sales Representatives and Laboratory Technicians.
- Monitor overtime and improve workload management.
- Strengthen employee engagement during the first three years of employment.
- Provide clearer career progression opportunities for early-career employees.
- Conduct regular retention interviews for high-risk employees.

---

## Folder Structure

```
Employee-Attrition-Prediction/

│── analysis.ipynb
│── HR_Attrition.csv
│── summary.docx
│── summary.pdf
│── README.md
│── requirements.txt
│
└── charts/
    ├── attrition_department.png
    ├── attrition_jobrole.png
    ├── income_boxplot.png
    ├── worklife_balance.png
    ├── tenure_group.png
    ├── correlation_heatmap.png
    ├── confusion_matrix.png
    ├── roc_curve.png
    └── feature_importance.png
```

---

## Future Improvements

- Deploy the model using Streamlit or Flask.
- Integrate real-time HR dashboards.
- Experiment with XGBoost, LightGBM, and CatBoost.
- Explain model predictions using SHAP values.
- Develop an automated employee risk scoring system.

---

## Author

**Aakancha Verma**

Machine Learning | Data Analytics | Python | Data Science