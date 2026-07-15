# Titanic Survival Prediction - Model Training

This project focuses on training and evaluating machine learning classification models to predict passenger survival on the Titanic dataset. The implementation includes data preprocessing, feature encoding, feature scaling, train-test splitting, model training, prediction, and performance evaluation.

## Project Overview

The goal of this project is to predict whether a passenger survived the Titanic disaster based on the available passenger features.

Two machine learning classification algorithms are implemented and evaluated:

* Logistic Regression
* Random Forest Classifier

The models are evaluated using accuracy, confusion matrix, and classification report metrics.

## Dataset

The project uses a cleaned version of the Titanic dataset:

`Titanic-Dataset-Cleaned.csv`

The target variable is:

`Survived`

The remaining columns are used as input features for model training.

## Project Workflow

The notebook follows the machine learning workflow below:

1. Import the required Python libraries.
2. Load the cleaned Titanic dataset.
3. Check the dataset for missing values.
4. Apply One-Hot Encoding to categorical features.
5. Separate features and the target variable.
6. Standardize the input features.
7. Split the dataset into training and testing sets.
8. Train a Logistic Regression model.
9. Evaluate the Logistic Regression model.
10. Train a Random Forest Classifier.
11. Evaluate the Random Forest Classifier.

## Data Preprocessing

### Missing Value Verification

The dataset is checked for missing values using:

```python
df.isnull().sum()
```

This helps verify that the cleaned dataset does not contain unexpected missing values before model training.

### One-Hot Encoding

The categorical columns `Sex` and `Embarked` are converted into numerical features using Pandas One-Hot Encoding:

```python
df = pd.get_dummies(
    df,
    columns=['Sex', 'Embarked']
)
```

### Features and Target

The dataset is divided into input features `X` and target variable `y`:

```python
X = df.drop("Survived", axis=1)
y = df["Survived"]
```

### Feature Scaling

The input features are standardized using `StandardScaler` from Scikit-learn:

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X = scaler.fit_transform(X)
```

Standardization transforms the features to a comparable scale, which is particularly useful for the Logistic Regression model.

## Train-Test Split

The dataset is divided into training and testing sets using an 80/20 split:

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

* Training data: 80%
* Testing data: 20%
* Random state: 42

The fixed random state ensures reproducibility.

## Model 1: Logistic Regression

The first classification model used in this project is Logistic Regression.

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(
    penalty='l2',
    C=1.5,
    solver='lbfgs',
    max_iter=500,
    random_state=42
)
```

### Hyperparameters

* `penalty='l2'`: Applies L2 regularization to help reduce overfitting.
* `C=1.5`: Controls the inverse strength of regularization.
* `solver='lbfgs'`: Uses the L-BFGS optimization algorithm.
* `max_iter=500`: Allows up to 500 iterations for convergence.
* `random_state=42`: Ensures reproducibility.

The model is trained using:

```python
model.fit(X_train, y_train)
```

Predictions are generated using:

```python
y_pred = model.predict(X_test)
```

## Model 2: Random Forest Classifier

The second model used in the project is a Random Forest Classifier.

```python
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=500,
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=2,
    max_features='sqrt',
    random_state=42,
    n_jobs=-1
)
```

### Hyperparameters

* `n_estimators=500`: Builds a forest consisting of 500 decision trees.
* `max_depth=5`: Limits the maximum depth of each tree to reduce overfitting.
* `min_samples_split=10`: Requires at least 10 samples to split an internal node.
* `min_samples_leaf=2`: Requires at least 2 samples in each leaf node.
* `max_features='sqrt'`: Considers the square root of the total number of features at each split.
* `random_state=42`: Ensures reproducible results.
* `n_jobs=-1`: Uses all available CPU cores for model training.

The model is trained using:

```python
model.fit(X_train, y_train)
```

Predictions are generated using:

```python
y_pred = model.predict(X_test)
```

## Model Evaluation

Both models are evaluated using the following classification metrics:

* Accuracy Score
* Confusion Matrix
* Classification Report
* Precision
* Recall
* F1-Score

The evaluation is performed using:

```python
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print(
    "\nClassification Report:\n",
    classification_report(y_test, y_pred)
)
```

These metrics provide a comprehensive assessment of each model's classification performance.

## Technologies Used

* Python
* Pandas
* Scikit-learn
* Jupyter Notebook

## Requirements

Install the required Python packages using:

```bash
pip install pandas scikit-learn jupyter
```

## How to Run

1. Clone or download the project repository.

2. Install the required dependencies:

```bash
pip install pandas scikit-learn jupyter
```

3. Make sure the cleaned Titanic dataset is available in your project directory.

4. Update the dataset path in the notebook if necessary:

```python
path = "path/to/Titanic-Dataset-Cleaned.csv"
```

5. Start Jupyter Notebook:

```bash
jupyter notebook
```

6. Open `model-training.ipynb`.

7. Run all cells sequentially to preprocess the dataset, train both models, and evaluate their performance.

## Project Structure

```text
.
├── model-training.ipynb
├── Titanic-Dataset-Cleaned.csv
└── README.md
```

## Conclusion

This project demonstrates a complete machine learning classification workflow for Titanic survival prediction. It preprocesses the dataset and trains two different classification algorithms: Logistic Regression and Random Forest Classifier.

The performance of both models can be compared using accuracy, confusion matrices, precision, recall, and F1-scores. This provides a foundation for selecting the better-performing model and further improving performance through hyperparameter tuning and additional feature engineering.
