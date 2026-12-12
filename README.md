# thiranex-project-1
Internship project on predictive model in machine learning

# ---------------------------------------------
# PROJECT: Predictive Modeling Using Machine Learning
# Description: Predict flower species using ML
# ---------------------------------------------

# Import required libraries
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Create output folder if it doesn't exist
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

print("\n====================================")
print(" PREDICTIVE MODELING PROJECT")
print("====================================")

# STEP 1: Load the dataset
print("\nStep 1: Loading the dataset...")

iris_data = load_iris()

# Store the dataset in a DataFrame
flower_data = pd.DataFrame(
    iris_data.data,
    columns=iris_data.feature_names
)

flower_data["Flower_Species"] = iris_data.target

# Display first five records
print("\nHere are some sample records:")
print(flower_data.head())

print("\nDataset Information:")
print(flower_data.info())

print("\nChecking for missing values:")
print(flower_data.isnull().sum())


# STEP 2: Separate input and output columns
print("\nStep 2: Preparing the data...")

# Input features used for prediction
input_features = flower_data.drop(
    "Flower_Species", axis=1
)

# Output we want the model to predict
target_values = flower_data["Flower_Species"]


# STEP 3: Split the data into training and testing
print("\nStep 3: Splitting the dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    input_features,
    target_values,
    test_size=0.20,
    random_state=42,
    stratify=target_values
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# STEP 4: Create and train machine learning models
print("\nStep 4: Training machine learning models...")

# Decision Tree Model
decision_tree = DecisionTreeClassifier(
    random_state=42
)

decision_tree.fit(X_train, y_train)

print("Decision Tree model trained successfully!")


# Random Forest Model
random_forest = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

random_forest.fit(X_train, y_train)

print("Random Forest model trained successfully!")


# STEP 5: Make predictions
print("\nStep 5: Making predictions...")

decision_predictions = decision_tree.predict(X_test)

forest_predictions = random_forest.predict(X_test)


# STEP 6: Check model accuracy
print("\nStep 6: Evaluating model performance...")

decision_accuracy = accuracy_score(
    y_test,
    decision_predictions
)

forest_accuracy = accuracy_score(
    y_test,
    forest_predictions
)

print("\nModel Accuracy Results")
print("----------------------")

print(
    "Decision Tree Accuracy:",
    round(decision_accuracy * 100, 2), "%"
)

print(
    "Random Forest Accuracy:",
    round(forest_accuracy * 100, 2), "%"
)


# STEP 7: Display detailed classification report
print("\nRandom Forest Classification Report:")
print(
    classification_report(
        y_test,
        forest_predictions,
        target_names=iris_data.target_names
    )
)


# STEP 8: Draw the confusion matrix
print("\nStep 8: Creating confusion matrix...")
matrix = confusion_matrix(
    y_test,
    forest_predictions
)
plt.figure(figsize=(8, 6))
sns.heatmap(
    matrix,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris_data.target_names,
    yticklabels=iris_data.target_names
)

plt.title("Random Forest - Confusion Matrix")
plt.xlabel("Predicted Flower")
plt.ylabel("Actual Flower")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png")
plt.show()

# STEP 9: Compare model performance
print("\nStep 9: Comparing model performance...")
model_names = ["Decision Tree", "Random Forest"]

model_scores = [
    decision_accuracy * 100,
    forest_accuracy * 100
]
plt.figure(figsize=(8, 5))

sns.barplot(
    x=model_names,
    y=model_scores,
    hue=model_names,
    palette="viridis",
    legend=False
)

plt.title("Machine Learning Model Accuracy")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)

for index, score in enumerate(model_scores):
    plt.text(
    index,score + 1,
    f"{score:.2f}%",
    ha="center"
    )
plt.tight_layout()
plt.savefig("outputs/model_comparison.png")
plt.show()


# STEP 10: Save the best performing model
print("\nStep 10: Saving the trained model...")

if forest_accuracy >= decision_accuracy:
    best_model = random_forest
    best_model_name = "Random Forest"
else:
    best_model = decision_tree
    best_model_name = "Decision Tree"

joblib.dump(best_model, "models/best_model.pkl")
qprint("Best model:", best_model_name)
print("Model saved successfully!")


# STEP 11: Predict a new flower
print("\nStep 11: Predicting a new flower...")
new_flower = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]],columns=iris_data.feature_names)
predicted_species = best_model.predict(new_flower)
flower_name = iris_data.target_names[predicted_species[0]]
print("\nNew Flower Details:")
print(new_flower)
print("\nPredicted Flower Species:", flower_name)
# PROJECT COMPLETED
print("\n====================================")
print(" PROJECT COMPLETED SUCCESSFULLY!")
print("====================================")
