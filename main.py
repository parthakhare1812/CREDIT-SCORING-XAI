import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_loader import load_german_credit_data
from src.preprocessor import preprocess_data
from src.model import train_interpretable_tree, evaluate_model
from src.explainer import save_text_rules, visualize_tree

def main():
    # 1. Load Data
    df = load_german_credit_data()
    
    # 2. Preprocess (Encode categories)
    X_train, X_test, y_train, y_test, encoder, feature_names = preprocess_data(df)
    
    # 3. Train White Box Model
    # Try changing max_depth to 4 or 5 to see the tree get more complex!
    clf = train_interpretable_tree(X_train, y_train, max_depth=3)
    
    # 4. Evaluate
    evaluate_model(clf, X_test, y_test)
    
    # 5. Explain (The Core Goal)
    # We need class names for the visualization (usually 'bad', 'good')
    class_names = clf.classes_.astype(str).tolist()
    
    # A. Text Rules
    save_text_rules(clf, feature_names)
    
    # B. Visual Plot
    visualize_tree(clf, feature_names, class_names)

if __name__ == "__main__":
    main()