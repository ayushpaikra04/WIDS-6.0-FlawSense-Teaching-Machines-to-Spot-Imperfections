"""Train and evaluate a small decision tree on Iris measurements."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path, help="Save the matrix instead of opening a window")
    args = parser.parse_args()

    # Load measurements as a pandas DataFrame, with a known label for each row.
    iris = load_iris(as_frame=True)
    data = iris.data.copy()
    data["label"] = iris.target.map(dict(enumerate(iris.target_names)))
    print(data.head())
    print("Class counts:\n", data["label"].value_counts())

    # Use only two measurements so the decision rules are easy to interpret.
    features = ["sepal length (cm)", "sepal width (cm)"]
    X = data[features]
    y = data["label"]

    # Stratify to keep class proportions similar in both sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # Fit learns rules from the training data. Predict applies them to unseen rows.
    model = DecisionTreeClassifier(max_depth=3, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    print(f"Test accuracy: {accuracy_score(y_test, predictions):.1%}")

    # Keep the test row indices so we can trace every mistake to its measurements.
    results = X_test.copy()
    results["actual"] = y_test
    results["predicted"] = predictions
    mistakes = results[results["actual"] != results["predicted"]]
    print("Incorrect predictions:\n", mistakes)

    # Rows are actual classes and columns are predicted classes.
    display = ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, labels=iris.target_names, cmap="Blues", colorbar=False
    )
    display.ax_.set_title("Iris test predictions")
    display.figure_.tight_layout()

    if args.save:
        display.figure_.savefig(args.save, dpi=150)
        plt.close(display.figure_)
    else:
        plt.show()


if __name__ == "__main__":
    main()
