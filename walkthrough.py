"""Small independent walkthrough reproduction with an explicit sample input."""
from sklearn.tree import DecisionTreeClassifier, export_text
import numpy as np

# Small teaching example: two numeric features and three labels.
X = np.array([
    [1.0, 1.0], [1.2, 0.9], [1.1, 1.3],
    [3.0, 3.1], [3.2, 2.9], [2.8, 3.0],
    [5.0, 1.0], [5.2, 1.2], [4.8, 0.8]
])
y = np.array(["A", "A", "A", "B", "B", "B", "C", "C", "C"])

tree = DecisionTreeClassifier(max_depth=3, random_state=42)
tree.fit(X, y)
print("Walkthrough sample input rows:", len(X))
print("Training accuracy:", round(tree.score(X, y), 4))
print("Predictions:", tree.predict([[1.1, 1.0], [3.1, 3.0], [5.1, 1.1]]).tolist())
print("Tree rules:")
print(export_text(tree, feature_names=["feature_1", "feature_2"]))
