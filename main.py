# ------------------------------------------
# EMPLOYEE PERFORMANCE DATA GENERATION
# ------------------------------------------

import pandas as pd
import numpy as np

# for reproducibility
np.random.seed(42)

# number of employees
num_employees = 500

# create dataset
data = pd.DataFrame({
    "EmployeeID": range(1, num_employees + 1),
    "Age": np.random.randint(22, 60, num_employees),
    "Gender": np.random.choice(["Male", "Female"], num_employees),
    "Department": np.random.choice(["HR", "IT", "Sales", "Finance"], num_employees),
    "Experience": np.random.randint(1, 20, num_employees),
    "Salary": np.random.randint(20000, 120000, num_employees),
    "TrainingHours": np.random.randint(5, 100, num_employees),
    "ProjectsHandled": np.random.randint(1, 15, num_employees),
    "WorkHoursPerWeek": np.random.randint(30, 60, num_employees),
    "SatisfactionScore": np.random.uniform(1, 10, num_employees)
})

# ------------------------------------------
# CREATE PERFORMANCE (TARGET VARIABLE)
# ------------------------------------------

# simulated performance score formula
performance_score = (
    0.3 * data["Experience"] +
    0.2 * data["TrainingHours"] +
    0.15 * data["ProjectsHandled"] +
    0.0001 * data["Salary"] +
    0.5 * data["SatisfactionScore"] +
    np.random.randn(num_employees) * 2
)

# convert into categories
data["Performance"] = pd.cut(
    performance_score,
    bins=[-10, 15, 30, 100],
    labels=["Low", "Medium", "High"]
)

# ------------------------------------------
# SAVE DATASET
# ------------------------------------------

data.to_csv("data/employee_data.csv", index=False)

# preview dataset
print("\n Dataset Created Successfully!\n")
print(data.head())
print("\nDataset Info:\n")
print(data.info())
print("\nDataset Shape:", data.shape)
# ------------------------------------------
# DATA CLEANING
# ------------------------------------------

print("\n Checking Missing Values:\n")
print(data.isnull().sum())

# No missing values expected (but good practice)
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------------------
# EDA VISUALIZATION
# ------------------------------------------

# 1. Performance Distribution
plt.figure()
sns.countplot(x='Performance', data=data)
plt.title("Employee Performance Distribution")
plt.savefig("outputs/performance_distribution.png")
plt.show()

# 2. Department vs Performance
plt.figure()
sns.countplot(x='Department', hue='Performance', data=data)
plt.title("Department vs Performance")
plt.savefig("outputs/department_performance.png")
plt.show()

# 3. Experience vs Performance
plt.figure()
sns.boxplot(x='Performance', y='Experience', data=data)
plt.title("Experience vs Performance")
plt.savefig("outputs/experience_performance.png")
plt.show()

# 4. Salary vs Performance
plt.figure()
sns.boxplot(x='Performance', y='Salary', data=data)
plt.title("Salary vs Performance")
plt.savefig("outputs/salary_performance.png")
plt.show()

# 5. Correlation Heatmap
plt.figure(figsize=(10,6))
sns.heatmap(data.select_dtypes(include=np.number).corr(), annot=True)
plt.title("Correlation Heatmap")
plt.savefig("outputs/correlation_heatmap.png")
plt.show()
# ------------------------------------------
# FEATURE ENGINEERING
# ------------------------------------------

print("\n Performing Feature Engineering...\n")

# Convert categorical variables to numeric
data_encoded = pd.get_dummies(data, drop_first=True)

# Separate target BEFORE encoding
y = data["Performance"]

# Encode only features (not target)
X = pd.get_dummies(data.drop("Performance", axis=1), drop_first=True)

print("Features Shape:", X.shape)
print("Target Shape:", y.shape)
from sklearn.model_selection import train_test_split

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n Data Split Done")
print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)
from sklearn.ensemble import RandomForestClassifier

# Create model
model = RandomForestClassifier(n_estimators=100, random_state=42)

# Train model
model.fit(X_train, y_train)

print("\n Model Training Completed")
# Predict on test data
y_pred = model.predict(X_test)

print("\n Prediction Completed")
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\n Model Accuracy:", accuracy)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\n Confusion Matrix:\n", cm)

# Classification Report
print("\n Classification Report:\n")
print(classification_report(y_test, y_pred))
plt.figure()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("outputs/confusion_matrix.png")
plt.show()
# ------------------------------------------
# SAVE RESULTS
# ------------------------------------------

with open("outputs/model_results.txt", "w") as f:
    f.write(f"Model Accuracy: {accuracy}\n\n")
    f.write("Confusion Matrix:\n")
    f.write(str(cm))
    f.write("\n\nClassification Report:\n")
    f.write(classification_report(y_test, y_pred))

print("\n Results saved to outputs/model_results.txt")
# ------------------------------------------
# SAVE SAMPLE PREDICTIONS
# ------------------------------------------

sample_results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

sample_results.head(20).to_csv("outputs/sample_predictions.csv", index=False)

print(" Sample predictions saved!")
# ------------------------------------------
# HR INSIGHTS
# ------------------------------------------

print("\n HR INSIGHTS:\n")

# 1. Count performance categories
performance_counts = data['Performance'].value_counts()
print("Performance Distribution:\n", performance_counts)

# 2. Average salary per performance
salary_insight = data.groupby('Performance')['Salary'].mean()
print("\nAverage Salary by Performance:\n", salary_insight)

# 3. Average experience
exp_insight = data.groupby('Performance')['Experience'].mean()
print("\nAverage Experience by Performance:\n", exp_insight)

# 4. Training impact
training_insight = data.groupby('Performance')['TrainingHours'].mean()
print("\nTraining Hours by Performance:\n", training_insight)
# Save insights to file
with open("outputs/hr_insights.txt", "w") as f:
    f.write("HR INSIGHTS\n\n")
    f.write("Performance Distribution:\n")
    f.write(str(performance_counts))

    f.write("\n\nAverage Salary:\n")
    f.write(str(salary_insight))

    f.write("\n\nAverage Experience:\n")
    f.write(str(exp_insight))

    f.write("\n\nTraining Hours:\n")
    f.write(str(training_insight))

print("\n HR Insights saved!")