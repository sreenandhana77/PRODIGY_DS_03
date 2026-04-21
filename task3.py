import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score

# -----------------------------
# LOAD DATASET
# -----------------------------
data = pd.read_csv("bank-full.csv", sep=';')

print(data.head())

# -----------------------------
# DATA PREPROCESSING
# -----------------------------

# Convert categorical → numeric
data = pd.get_dummies(data, drop_first=True)

# -----------------------------
# SPLIT DATA
# -----------------------------

X = data.drop('y_yes', axis=1)   # Features
y = data['y_yes']                # Target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# MODEL (Decision Tree)
# -----------------------------

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# -----------------------------
# PREDICTION
# -----------------------------

y_pred = model.predict(X_test)

# -----------------------------
# RESULT
# -----------------------------

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# -----------------------------
# TREE VISUALIZATION
# -----------------------------

plt.figure(figsize=(20,10))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=["No", "Yes"],
    filled=True,
    max_depth=3
)

plt.title("Decision Tree Visualization")
plt.show()