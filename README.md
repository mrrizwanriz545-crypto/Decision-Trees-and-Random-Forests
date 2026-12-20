# Task 5: Decision Trees and Random Forests

## Objective
Learn tree-based models for classification, understand overfitting, compare a Decision Tree with a Random Forest, interpret feature importance, visualize a tree, and evaluate models using cross-validation.

## Dataset
This project uses the **Breast Cancer Wisconsin (Diagnostic)** dataset from scikit-learn. The dataset is included in `data/breast_cancer_dataset.csv`, so no separate download is required. The target column is `target` (0 = malignant, 1 = benign).

## Project contents
- `data/breast_cancer_dataset.csv` — dataset used for training and evaluation.
- `src/train_models.py` — complete Python implementation.
- `outputs/` — generated charts and CSV result summaries (created/updated when the script runs).
- `requirements.txt` — required Python packages.

## Models and steps
1. Train an unrestricted Decision Tree to observe possible overfitting.
2. Train a depth-controlled Decision Tree (`max_depth=4`) to limit model complexity.
3. Train a Random Forest with 200 trees and compare training/test accuracy.
4. Visualize the controlled Decision Tree.
5. Plot the Random Forest confusion matrix.
6. Rank and visualize the 15 most important features.
7. Evaluate the controlled Decision Tree and Random Forest using stratified 5-fold cross-validation.

## How to run
Use Python 3.10 or newer.

```bash
pip install -r requirements.txt
python src/train_models.py
```

After execution, check the `outputs` folder for:
- `decision_tree.png`
- `random_forest_confusion_matrix.png`
- `feature_importance.png`
- `model_comparison.csv`
- `top_feature_importances.csv`
- `cross_validation_results.csv`

## Key concepts
- **Decision Tree:** predicts by applying a sequence of feature-based rules arranged as a tree.
- **Entropy:** measures impurity or uncertainty in a set of class labels.
- **Information gain:** reduction in entropy after splitting the data.
- **Random Forest:** combines predictions from many decision trees; averaging/voting generally reduces variance compared with a single tree.
- **Overfitting:** when a model learns training-specific patterns and performs less well on unseen data. Limiting depth and increasing minimum samples per split can help.
- **Bagging:** trains models on bootstrap samples and combines their predictions.
- **Feature importance:** estimates how much each feature contributes to the fitted forest's decisions. It is a model-specific ranking, not proof of causation.
- **Cross-validation:** evaluates performance over multiple train/validation folds.

## Interview questions — short answers
1. **How does a decision tree work?** It repeatedly splits data using feature conditions, then predicts using the class or value at a leaf.
2. **What are entropy and information gain?** Entropy measures class uncertainty; information gain measures how much a split reduces that uncertainty.
3. **How is Random Forest better than a single tree?** Combining many varied trees usually improves stability and reduces overfitting, although it is less interpretable.
4. **What is overfitting and how can it be prevented?** It is strong performance on training data but weaker generalization. Limit depth, set minimum leaf/split sizes, prune, or use ensembles and cross-validation.
5. **What is bagging?** Training separate models on bootstrap samples and combining their predictions.
6. **How do you visualize a decision tree?** Use scikit-learn's `plot_tree()` or export the tree to Graphviz.
7. **How do you interpret feature importance?** Higher values indicate greater contribution to the model's split decisions; validate interpretation because importance can be biased by feature properties and correlated inputs.
8. **What are the pros/cons of Random Forests?** Pros: strong generalization, handles nonlinear relationships, and provides feature rankings. Cons: less interpretable, more computationally expensive, and can use more memory than one tree.

## Note
This is an educational classification exercise, not a medical diagnostic tool. Results depend on the train/test split and model settings.
