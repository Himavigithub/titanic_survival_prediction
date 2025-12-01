

#  STEP 1: Import required libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report
import os

# ---------------------------------------------------------
#  STEP 2: Create a folder to save screenshots
os.makedirs("screenshots", exist_ok=True)

# ---------------------------------------------------------
#  STEP 3: Load the Titanic dataset
print(" Loading Titanic dataset...")
titanic = sns.load_dataset('titanic')

print("\n✅ First 5 rows of dataset:")
print(titanic.head())

# ---------------------------------------------------------
#  STEP 4: Check missing values
print("\n Checking for missing values:")
print(titanic.isnull().sum())

# ---------------------------------------------------------
#  STEP 5: Clean and select useful columns
titanic = titanic[['survived', 'pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked', 'alone']]

# Fill missing values
titanic['age'].fillna(titanic['age'].median(), inplace=True)
titanic['embarked'].fillna(titanic['embarked'].mode()[0], inplace=True)

print("\n✅ Remaining columns after cleaning:")
print(titanic.columns)

# ---------------------------------------------------------
# STEP 6: Convert categorical variables using One-Hot Encoding
titanic_encoded = pd.get_dummies(titanic, columns=['sex', 'embarked'], drop_first=True)
print("\n Encoded features:")
print(titanic_encoded.head())

# ---------------------------------------------------------
#  STEP 7: Visualize survival count
plt.figure(figsize=(6, 4))
sns.countplot(x='survived', data=titanic)
plt.title("Survival Count")
plt.savefig("screenshots/1_survival_count.png")
plt.close()

# ---------------------------------------------------------
#  STEP 8: Correlation Heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(titanic_encoded.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.savefig("screenshots/2_correlation_heatmap.png")
plt.close()

# ---------------------------------------------------------
#  STEP 9: Split data into train/test sets
X = titanic_encoded.drop('survived', axis=1)
y = titanic_encoded['survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\n Training samples:", len(X_train), ", Testing samples:", len(X_test))

# ---------------------------------------------------------
# STEP 10: Train Logistic Regression Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
print("\n🤖 Model training complete!")

# ---------------------------------------------------------
# STEP 11: Model Evaluation
y_pred = model.predict(X_test)

print("\n Model Performance:")
print("Accuracy: ", round(accuracy_score(y_test, y_pred), 3))
print("Precision:", round(precision_score(y_test, y_pred), 3))
print("Recall:   ", round(recall_score(y_test, y_pred), 3))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Save confusion matrix
plt.figure(figsize=(5, 4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("screenshots/3_confusion_matrix.png")
plt.close()

# ---------------------------------------------------------
# 🧍‍♀️ STEP 12: Predict for a Sample Passenger (Fixed)
sample_passenger = pd.DataFrame({
    'pclass': [2],
    'age': [30],
    'sibsp': [1],
    'parch': [0],
    'fare': [20.0],
    'alone': [False],       #  fixed missing feature
    'sex_male': [1],
    'embarked_Q': [0],
    'embarked_S': [1]
})

# Align columns with training data
sample_passenger = sample_passenger.reindex(columns=X.columns, fill_value=0)

sample_pred = model.predict(sample_passenger)
print("\n🧍‍♀️ Sample Passenger Prediction (1 = Survived, 0 = Not Survived):", sample_pred[0])

print("\n🎉 Titanic Survival Prediction Project Completed Successfully!")
