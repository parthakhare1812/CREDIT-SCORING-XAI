from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

def train_interpretable_tree(X_train, y_train, max_depth=3):
    """
    Trains a constrained Decision Tree for maximum interpretability.
    """
    print(f"Training Decision Tree with max_depth={max_depth}...")
    
    # criterion='entropy': Information Gain usually creates slightly more balanced trees
    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        criterion='entropy', 
        random_state=42
    )
    
    clf.fit(X_train, y_train)
    return clf

def evaluate_model(clf, X_test, y_test):
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {acc:.2%}")
    # Note: Accuracy might be lower than a Neural Net, but we gain Explainability
    return acc