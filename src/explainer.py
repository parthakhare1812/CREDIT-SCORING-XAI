from sklearn.tree import export_text, plot_tree
import matplotlib.pyplot as plt
import os

def save_text_rules(clf, feature_names, output_file="output/decision_tree_rules.txt"):
    """
    Extracts logical rules from the tree and saves to a text file.
    """
    print("Generating IF-THEN rules...")
    
    # export_text creates a string representation of the tree logic
    rules = export_text(clf, feature_names=feature_names)
    
    if not os.path.exists("output"):
        os.makedirs("output")
        
    with open(output_file, "w") as f:
        f.write("CREDIT SCORING RULES (White Box Model)\n")
        f.write("======================================\n")
        f.write(rules)
        
    print(f"Rules saved to {output_file}")

def visualize_tree(clf, feature_names, class_names, output_file="output/decision_tree_plot.png"):
    """
    Plots the actual decision tree graph.
    """
    print("Generating Tree Diagram...")
    
    plt.figure(figsize=(20, 10))
    plot_tree(clf, 
              feature_names=feature_names, 
              class_names=class_names,
              filled=True,      # Colors the nodes based on class majority
              rounded=True,     # Makes nodes look nicer
              fontsize=10)
    
    plt.title("Credit Risk Decision Logic")
    plt.savefig(output_file, dpi=300)
    print(f"Plot saved to {output_file}")