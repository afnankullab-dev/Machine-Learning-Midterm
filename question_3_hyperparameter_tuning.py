# Question 3: Hyperparameter Tuning
# Dataset: Iris | Model: Random Forest

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Load the Iris dataset
data = load_iris()
X = data.data
y = data.target

# 2. Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Create the Random Forest model
model = RandomForestClassifier(random_state=42)

# 4. Define the parameter grid from the exam
param_grid = {
    "n_estimators": [50, 100, 150],
    "max_depth": [2, 3, 5, None],
    "min_samples_split": [2, 4, 6]
}

# 5. Use GridSearchCV with 5-fold cross-validation
grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

# 6. Display the best parameters
print("Best parameters:")
print(grid_search.best_params_)

print("\\nBest cross-validation accuracy:")
print(grid_search.best_score_)

# 7. Evaluate the final model on the test set
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("\\nTest accuracy:", accuracy)

