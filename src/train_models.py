"""
Task 5: Decision Trees and Random Forests
Dataset: Breast Cancer Wisconsin (Diagnostic), exported to data/breast_cancer_dataset.csv
Run: python src/train_models.py
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "breast_cancer_dataset.csv"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load data
data = pd.read_csv(DATA_PATH)
X = data.drop(columns=["target"])
y = data["target"]

# Stratified split preserves the class proportions in both sets.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 1. Unrestricted tree: useful for observing overfitting.
deep_tree = DecisionTreeClassifier(random_state=42)
deep_tree.fit(X_train, y_train)

# 2. Controlled tree: limit depth to improve generalization.
tree_model = DecisionTreeClassifier(max_depth=4, min_samples_split=10,
                                    random_state=42)
tree_model.fit(X_train, y_train)

# 3. Random Forest: ensemble of trees trained on bootstrap samples.
forest_model = RandomForestClassifier(
    n_estimators=200, max_depth=None, min_samples_split=2,
    random_state=42, n_jobs=-1
)
forest_model.fit(X_train, y_train)

models = {
    "Unrestricted Decision Tree": deep_tree,
    "Depth-Controlled Decision Tree": tree_model,
    "Random Forest": forest_model
}

# Record training/test accuracy for an overfitting comparison.
summary_rows = []
for name, model in models.items():
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))
    summary_rows.append({
        "Model": name,
        "Training Accuracy": train_acc,
        "Test Accuracy": test_acc
    })
    print(f"\n{name}")
    print(f"Training accuracy: {train_acc:.4f}")
    print(f"Test accuracy:     {test_acc:.4f}")
    print(classification_report(y_test, model.predict(X_test),
                                target_names=["malignant", "benign"]))

pd.DataFrame(summary_rows).to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

# 4. Visualize the controlled decision tree.
plt.figure(figsize=(24, 12))
plot_tree(
    tree_model, feature_names=X.columns,
    class_names=["malignant", "benign"],
    filled=True, rounded=True, fontsize=7
)
plt.title("Decision Tree Classifier (max_depth=4)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "decision_tree.png", dpi=180, bbox_inches="tight")
plt.close()

# 5. Random Forest confusion matrix.
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_estimator(
    forest_model, X_test, y_test,
    display_labels=["malignant", "benign"], cmap="Blues", ax=ax
)
ax.set_title("Random Forest - Confusion Matrix")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "random_forest_confusion_matrix.png", dpi=180)
plt.close()

# 6. Feature importance.
importance = pd.Series(
    forest_model.feature_importances_, index=X.columns
).sort_values(ascending=False)
importance.head(15).to_csv(OUTPUT_DIR / "top_feature_importances.csv",
                           header=["Importance"])
plt.figure(figsize=(10, 7))
importance.head(15).sort_values().plot(kind="barh")
plt.xlabel("Feature importance")
plt.title("Top 15 Random Forest Feature Importances")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=180)
plt.close()

# 7. Stratified 5-fold cross-validation on the training data.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, model in [
    ("Depth-Controlled Decision Tree", tree_model),
    ("Random Forest", forest_model)
]:
    scores = cross_val_score(model, X_train, y_train, cv=cv,
                             scoring="accuracy", n_jobs=-1)
    print(f"{name} 5-fold CV accuracy: "
          f"{scores.mean():.4f} +/- {scores.std():.4f}")

cv_rows = []
for name, model in [
    ("Depth-Controlled Decision Tree", tree_model),
    ("Random Forest", forest_model)
]:
    scores = cross_val_score(model, X_train, y_train, cv=cv,
                             scoring="accuracy", n_jobs=-1)
    cv_rows.append({
        "Model": name,
        "Mean CV Accuracy": scores.mean(),
        "CV Standard Deviation": scores.std()
    })
pd.DataFrame(cv_rows).to_csv(OUTPUT_DIR / "cross_validation_results.csv",
                             index=False)

print("\nCompleted. Charts and result CSV files are saved in the outputs folder.")
