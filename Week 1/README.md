# Titanic Dataset — Data Cleaning & Exploratory Analysis

## AI & ML Internship Track — Week 1 Task

## 📌 Overview

This repository contains a Data Cleaning and Exploratory Data Analysis (EDA) project performed on the **Titanic dataset**. The goal of this task was to take a raw, slightly messy dataset and prepare it for analysis using Python and Pandas — one of the most fundamental skills in the AI/ML pipeline.

## 📂 Dataset

- **Source:** [Kaggle - Titanic Dataset](https://github.com/YousifCreates/Titanic-Survival-Prediction-ML/blob/main/Titanic%20Dataset/train.csv)
- **Rows:** 891
- **Columns:** Survived, Pclass, Sex, Age, SibSp, Parch, Fare, Embarked (after cleaning)

## 🧹 What Was Done

1. **Loaded the dataset** using Pandas and inspected its structure with `df.head()` and `df.info()`.
2. **Removed unnecessary columns** (`PassengerId`, `Name`, `Ticket`, `Cabin`) that didn't contribute to the analysis.
3. **Generated summary statistics** using `df.describe()` to understand the distribution of numerical columns.
4. **Checked for missing values** using `df.isnull().sum()`.
5. **Handled missing values:**
   - Filled missing `Age` values using the median age grouped by `Pclass` and `Sex`.
   - Filled missing `Embarked` values using the mode (most frequent port).
6. **Checked and removed duplicate rows** using `df.duplicated().sum()` and `df.drop_duplicates()`.
7. **Created visualizations** using Matplotlib and Seaborn:
   - Histogram of Age distribution
   - Line chart of Survival Rate by Age Group
   - Bar chart of Survival Rate by Passenger Class

## 📊 Key Insights

- Passengers were mostly concentrated in the 20–40 age range.
- Survival rate varied notably across age groups.
- Passenger class had a strong impact on survival rate, with 1st class passengers having a higher survival rate than 2nd and 3rd class.

## 🛠️ Tools & Libraries

- Python
- Pandas
- Matplotlib
- Seaborn
- Jupyter Notebook

## 🚀 How to Run

1. Clone this repository:
```bash
   git clone https://github.com/YousifCreates/VortexTech-Tasks
   cd VortexTech-Tasks/Week-1
```

2. Install the required libraries:
```bash
   pip install pandas matplotlib seaborn jupyter
```

3. Launch Jupyter Notebook:
```bash
   jupyter notebook
```

4. Open the notebook file and run all cells.

## 📁 Repository Structure
```
VortexTech-Tasks/Week-1/
│
├── Datasets/
│   └── Titanic-Dataset.csv
├── titanic-eda.ipynb
└── README.md
```

## ✍️ Author

Muhammad Yousif Memon
AI Engineering Student | AI Automation & Robotics Instructor