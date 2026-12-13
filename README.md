# Telecom Customer Churn Prediction & Analytics

An end-to-end machine learning project that explores telecom customer churn data, trains and compares five classification algorithms, and serves the final model through an interactive Streamlit app.

| 5 | SVC | 90.5% |
|:---:|:---:|:---:|
| Classification algorithms | Selected model | Reported test accuracy |

**Tech stack:** Python | Pandas | NumPy | Matplotlib | Scikit-learn | Joblib | Streamlit

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Business Problem](#2-business-problem)
3. [Project Objectives](#3-project-objectives)
4. [Dataset](#4-dataset)
5. [Exploratory Data Analysis (EDA)](#5-exploratory-data-analysis-eda)
6. [Data Cleaning and Preprocessing](#6-data-cleaning-and-preprocessing)
7. [Model Development and Training](#7-model-development-and-training)
8. [Hyperparameter Tuning](#8-hyperparameter-tuning)
9. [Final Model and Performance](#9-final-model-and-performance)
10. [Streamlit Application](#10-streamlit-application)
11. [Technologies and Libraries](#11-technologies-and-libraries)
12. [Project Files and Repository Structure](#12-project-files-and-repository-structure)
13. [Installation and Setup](#13-installation-and-setup)
14. [Running the Project](#14-running-the-project)
15. [Limitations and Future Improvements](#15-limitations-and-future-improvements)
16. [Conclusion](#16-conclusion)
17. [Dataset Attribution](#17-dataset-attribution)

---

## 1. Project Overview

Telecom Customer Churn Prediction & Analytics is an end-to-end machine learning project that explores customer churn data, prepares selected customer attributes, trains and compares classification algorithms, and uses a Support Vector Classifier (SVC) to predict whether a customer is likely to leave a telecom service.

The project was developed in Python using the Scikit-learn machine learning library. A Streamlit application provides an interactive interface where a user can enter customer details and receive a churn prediction. The trained estimator and preprocessing scaler are saved as reusable files with Joblib.

## 2. Business Problem

Customer churn occurs when a customer stops using a company's products or services. For a telecommunications provider, losing customers can reduce recurring revenue and increase the cost of acquiring replacement customers. Understanding which customer characteristics are associated with churn can help a business investigate retention risks and plan customer-retention initiatives.

This project treats churn prediction as a binary classification problem: the model predicts one of two classes, **Churn (Yes)** or **Churn (No)**, based on a selected set of customer attributes.

## 3. Project Objectives

- Load and inspect a telecom customer churn dataset.
- Explore customer and churn patterns using descriptive statistics, grouping, and visualizations.
- Prepare selected input features and convert categorical values into numerical representations.
- Standardize numerical inputs using `StandardScaler`.
- Train and compare five supervised classification algorithms.
- Use `GridSearchCV` with five-fold cross-validation to tune model hyperparameters.
- Select the best SVC estimator from the tuning process and save it for reuse.
- Provide an interactive Streamlit interface for individual customer churn predictions.

## 4. Dataset

The project uses the **Telecom Customer Churn Insights for Analysis** dataset hosted on Kaggle.

Dataset source: https://www.kaggle.com/datasets/abdullah0a/telecom-customer-churn-insights-for-analysis

The dataset is loaded locally from a CSV file named `customer_churn_data.csv`. The notebook inspects the dataset using `head()`, `info()`, `describe()`, missing-value counts, duplicate counts, and numeric-column correlation.

The model uses four selected input features rather than every available dataset column:

| Feature | Description / role |
|---|---|
| `Age` | Customer age. |
| `Gender` | Customer gender; encoded as Female = 1 and all other values = 0 in the notebook. |
| `Tenure` | Length of time the customer has been with the service, as represented in the dataset. |
| `MonthlyCharges` | Customer's monthly service charges. |

The target variable is `Churn`. It is converted to a binary label: **Yes = 1** and **No = 0**.

## 5. Exploratory Data Analysis (EDA)

The notebook performs initial data inspection and explores relationships between customer attributes and churn. The analysis includes:

- Dataset structure and data types using `DataFrame.info()`.
- Missing-value counts using `isna().sum().sum()`.
- Duplicate-row counts using `duplicated().sum()`.
- Descriptive statistics for numerical columns using `describe()`.
- Correlation analysis for numerical columns.
- A pie chart showing the distribution of `Churn` (Yes/No).
- Average `MonthlyCharges` grouped by churn status, and by churn status and gender.
- Average `Tenure` and `Age` grouped by churn status.
- Average `MonthlyCharges` grouped by `ContractType`, displayed as a bar chart.
- Histograms showing the distributions of `MonthlyCharges` and `Tenure`.

These analyses help inspect the dataset and identify patterns worth investigating. The notebook contains exploratory group averages and visualizations; it does not establish that any observed relationship is causal.

## 6. Data Cleaning and Preprocessing

### 6.1 Missing values and duplicates

The notebook checks the total number of missing values and fills missing values in the `InternetService` column with an empty string. It also checks for duplicate rows. The provided code does not show a general missing-value treatment for every column or a step that removes duplicate rows, so this documentation does not claim that all missing values or duplicates were removed.

### 6.2 Feature selection

Four columns are selected as model inputs: `Age`, `Gender`, `Tenure`, and `MonthlyCharges`. `Churn` is selected separately as the target variable.

### 6.3 Categorical encoding

The notebook uses a lambda function with Pandas `apply()` to convert `Gender` into numeric values (Female = 1, otherwise = 0). The target `Churn` is encoded as Yes = 1 and No = 0. This allows the selected categorical values to be used by Scikit-learn estimators.

```python
X["Gender"] = X["Gender"].apply(lambda x: 1 if x == "Female" else 0)
Y["Churn"] = Y["Churn"].apply(lambda x: 1 if x == "Yes" else 0)
```

### 6.4 Train-test split

The data is split into training and testing subsets using `train_test_split()` with `test_size = 0.2`. This allocates 80% of the observations to training and 20% to testing. The shown code does not set `random_state` or `stratify`, so the exact split and class proportions may vary between runs.

### 6.5 Feature scaling

`StandardScaler` is used to standardize the input features. The scaler is fitted on `X_train` using `fit_transform()`, which learns the training-set means and standard deviations and transforms the training features. `X_test` is transformed using the already fitted scaler. This is the correct order because the test data should not be used to fit preprocessing.

```python
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

The fitted scaler is saved to `scaler.pkl` using `joblib.dump()` so that the same scaling parameters can be reused when new customer information is submitted to the application.

## 7. Model Development and Training

Five supervised machine learning classification algorithms are trained and evaluated using the same training and testing split.

| Algorithm | Scikit-learn estimator | Purpose |
|---|---|---|
| Logistic Regression | `LogisticRegression` | A linear classification baseline that estimates class probabilities. |
| K-Nearest Neighbors | `KNeighborsClassifier` | Classifies a customer based on nearby training observations. |
| Support Vector Classifier | `SVC` | Finds a decision boundary that separates classes, using a selected kernel. |
| Decision Tree | `DecisionTreeClassifier` | Learns decision rules by splitting the feature space. |
| Random Forest | `RandomForestClassifier` | Combines multiple decision trees to produce a classification. |

The notebook evaluates predictions using `accuracy_score()`, which compares predicted labels with the actual labels in `y_test`. The `modelperformance()` helper function prints this accuracy.

## 8. Hyperparameter Tuning

`GridSearchCV` is used to test combinations of hyperparameters for KNN, SVC, Decision Tree, and Random Forest. Each grid search uses `cv = 5`, meaning five-fold cross-validation on the training data. The estimator's `best_params_` attribute reports the best parameter combination found by the search.

| Model | Hyperparameters explored |
|---|---|
| K-Nearest Neighbors | `n_neighbors`: 3, 5, 7, 9; `weights`: uniform, distance |
| SVC | `C`: 0.01, 0.1, 0.5, 1; `kernel`: linear, rbf, poly |
| Decision Tree | `criterion`: gini, entropy; `splitter`: best, random; `max_depth`: None, 10, 20, 30; `min_samples_split`: 2, 5, 10; `min_samples_leaf`: 1, 2, 4 |
| Random Forest | `n_estimators`: 32, 64, 128, 256; `max_features`: 2, 3, 4; `bootstrap`: True, False |

Logistic Regression is trained directly in the notebook without a `GridSearchCV` parameter grid. For the tuned estimators, `GridSearchCV` selects hyperparameters using cross-validation on the training data; the held-out test set is then used for evaluation.

## 9. Final Model and Performance

The selected model is the best estimator returned by the SVC grid search. The notebook retrieves it through `gridsvc.best_estimator_` and saves it as `model.pkl`.

```python
best_model = gridsvc.best_estimator_
joblib.dump(best_model, "model.pkl")
```

> **Reported accuracy: 90.5% (0.905)**

Accuracy is the proportion of test observations that the model classified correctly. It is a useful initial metric, but it does not show how well the model identifies the churn class specifically.
<div align="center">
  <img src="images/model_performance.PNG" alt="output" width="500">
</div>

## 10. Streamlit Application

The project includes an interactive Streamlit web application intended to demonstrate the trained model. The application uses the saved `model.pkl` and `scaler.pkl` files so that it can make predictions without retraining the model each time it starts.

The prediction interface accepts the following customer details:

- Age
- Gender
- Tenure
- MonthlyCharges

The application applies the same gender encoding used during training (Female = 1, Male = 0), transforms the input with the saved scaler, and passes the transformed values to the saved SVC model. It then presents the predicted churn class (**Churn** or **Not Churn**).
<div align="center">
  <img src="images/streamlit.PNG" alt="output" width="500">
</div>

<!-- TODO: add screenshots of the app and any input validation details after checking app.py -->

## 11. Technologies and Libraries

| Technology | Use in the project |
|---|---|
| Python | Main programming language. |
| Pandas | Loading, inspecting, cleaning, and grouping tabular data. |
| NumPy | Numerical computing support. |
| Matplotlib | Creating EDA visualizations. |
| Scikit-learn | Data splitting, scaling, classification models, hyperparameter search, and evaluation. |
| Joblib | Saving the fitted scaler and trained model. |
| Streamlit | Interactive web application interface. |

## 12. Project Files and Repository Structure

```text
customer-churn-prediction/
|-- app.py                     # Streamlit application
|-- notebook.ipynb             # Notebook: EDA, training, evaluation
|-- customer_churn_data.csv    # Dataset (or download link)
|-- model.pkl                  # Trained SVC model
|-- scaler.pkl                 # Fitted StandardScaler
|-- README.md                  # This documentation
```

Adjust the filenames to match the files actually present in your repository.

## 13. Installation and Setup

1. **Clone the repository**

   ```bash
   git clone <your-repository-url>
   cd customer-churn-prediction
   ```

2. **Create and activate a virtual environment (recommended)**

   ```bash
   python -m venv .venv

   # Windows PowerShell
   .venv\Scripts\Activate.ps1

   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install the required libraries**

   ```bash
   pip install pandas numpy matplotlib scikit-learn joblib streamlit
   ```

   If a `requirements.txt` file is included, install dependencies with:

   ```bash
   pip install -r requirements.txt
   ```

4. **Check file locations.** Make sure the dataset and the saved model/scaler files are in the locations expected by the notebook and the Streamlit application. The notebook expects `customer_churn_data.csv`.

## 14. Running the Project

### Run the Streamlit application

```bash
streamlit run app.py
```

After the command starts successfully, Streamlit displays a local URL in the terminal. Open that URL in a web browser to use the application. It'll look something like this:

### Run the notebook

Open the Jupyter Notebook in Jupyter or a compatible editor such as VS Code. Ensure the dataset CSV is available at the path referenced in the notebook, then execute the cells in order to reproduce the data exploration, preprocessing, training, and model-saving steps.

## 15. Limitations and Future Improvements

- Set `random_state` and `stratify=y` in `train_test_split()` to make the split reproducible and preserve class proportions.
- Use a Scikit-learn `Pipeline` to combine scaling and model training, reducing the risk of preprocessing mistakes during cross-validation.
- Review missing values across all columns and define an explicit, documented strategy for each relevant feature.
- Investigate duplicate records and decide whether they should be removed based on the dataset's meaning.
- Evaluate class balance and consider class weights or resampling only if the data and evaluation indicate that imbalance is a concern.
- Validate user inputs in the Streamlit interface and handle unexpected or out-of-range values.
- Test the final model on a separate, representative dataset before using predictions for real business decisions.

## 16. Conclusion

This project demonstrates an end-to-end supervised machine learning workflow for telecom customer churn prediction. It combines exploratory data analysis, categorical encoding, feature scaling, model comparison, cross-validated hyperparameter tuning, model persistence, and an interactive Streamlit demonstration. The SVC model was selected as the final estimator and achieved a reported test accuracy of 90.5%.

The project provides a practical foundation for exploring how machine learning can support customer-retention analysis. Its results should be interpreted alongside additional evaluation metrics and validation on representative data before any operational use.

## 17. Dataset Attribution

- **Dataset:** Telecom Customer Churn Insights for Analysis
- **Platform:** Kaggle
- **Source:** https://www.kaggle.com/datasets/abdullah0a/telecom-customer-churn-insights-for-analysis

Please review and follow the dataset publisher's license and usage conditions when sharing the dataset or derived materials.
