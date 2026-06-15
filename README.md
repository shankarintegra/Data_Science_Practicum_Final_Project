# Data Science Practicum Final Project on LA Crime Report Analysis and Model Accuracy

## Project Overview

This project performs Exploratory Data Analysis (EDA) and Machine Learning modeling on the Los Angeles Crime Dataset. The goal is to analyze crime patterns, trends, and build predictive models to classify or understand 
crime behavior.

## Dataset

As dataset size is around 255MB where we cannot upload the file more than 25MB because of this limitation, uploaded the dataset in the google drive and here is the link to view the dataset - https://drive.google.com/file/d/1evoroCFr0pl0SmGFnSMMldIzQTBGUzrs/view?usp=drive_link

## Dataset Description

The dataset contains records of crime incidents reported in Los Angeles, including:

Date and time of occurrence,
Crime type, 
Location details, 
Premise description, 
Weapon information and 
Status of case

## Objectives
Clean and preprocess real-world crime data, 
Handle missing values and inconsistent formats, 
Perform exploratory data analysis (EDA), 
Visualize crime trends over time and location, 
Build machine learning models for prediction/classification and
Compare multiple ML algorithms

## Data Preprocessing

### Steps performed:

Removed unnecessary columns (e.g., index, duplicate IDs), 
Handled missing values using fillna(), 
Converted date columns using pd.to_datetime(), 
Encoded categorical variables using Label Encoding / One-Hot Encoding and
Removed or corrected invalid column names (e.g., TIME OCC issues)

## Exploratory Data Analysis (EDA)

### Key insights explored:

Crime distribution by category, 
Most common crime types, 
Crime trends over time, 
Hotspot locations in Los Angeles and 
Crime frequency by time of day

## Example visualizations:

Bar charts for crime counts, 
Heatmaps for correlations and 
Time-series plots for crime trends

## Machine Learning Models Used

The following models were applied:

Logistic Regression, 
Random Forest Classifier, 
Decision Tree Classifier and 
Gaussian Naive Bayes

### Model Evaluation

Evaluation techniques:

Train-test split (80/20), 
10-fold Cross Validation and 
Accuracy Score

### Classification Report

Example:

from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(random_state=42)
scores = cross_val_score(rf, X_train, y_train, cv=10)

print("Mean Accuracy:", scores.mean())

## Results
Random Forest performed best among all models, 
Cross-validation improved reliability of results and 
Feature encoding significantly improved model performance

## Challenges Faced
Missing values in multiple columns,
Categorical variables causing conversion errors,
Date formatting inconsistencies, 
Model convergence warnings (Logistic Regression) and 
Feature scaling requirement for some models

## Technologies Used
Python,  
Pandas, 
NumPy, 
Matplotlib / Seaborn, 
Scikit-learn and 
Jupyter Notebook

## Author

Gowri Shankar Chinamuttevi
