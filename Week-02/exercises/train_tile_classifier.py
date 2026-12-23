"""Week 2 starter. Complete the five TODO steps in main."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

FEATURE_COLUMNS = ["edge_ratio", "dark_ratio", "mean_brightness"]
CLASS_LABELS = ["clean", "crack", "blowhole"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path)
    args = parser.parse_args()

    if not args.csv_file.is_file():
        parser.error(f"Dataset not found: {args.csv_file}")

    data = pd.read_csv(args.csv_file)
    print(data.head())

    # TODO 1: Print the shape, missing-value counts, and class counts.
    print("\nShape:", data.shape)
    print("\nMissing values:")
    print(data.isna().sum())
    print("\nClass counts:")
    print(data["label"].value_counts())

    # TODO 2: Select the numeric measurement columns as X and the label as y.
    # Keep tile_id out of X so the model learns from measurements.
    X = data[FEATURE_COLUMNS]
    y = data["label"]

    # TODO 3: Make the stratified train-test split and fit the decision tree.
    # Use the test size, seed and max_depth specified in ASSIGNMENT.md.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )
    print(f"\nTrain rows: {len(X_train)}, Test rows: {len(X_test)}")

    model = DecisionTreeClassifier(max_depth=3, random_state=42)
    model.fit(X_train, y_train)

    # TODO 4: Predict the test labels and print test accuracy.
    # Plot the confusion matrix with labels=["clean", "crack", "blowhole"].
    # Hint: use ConfusionMatrixDisplay.from_predictions and save its figure_
    # to "tile-confusion.png", then close it with plt.close().
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"\nTest accuracy: {acc:.4f}")

    disp = ConfusionMatrixDisplay.from_predictions(
        y_test,
        preds,
        labels=CLASS_LABELS,
        display_labels=CLASS_LABELS,
        cmap="Blues",
        colorbar=False,
    )
    disp.figure_.tight_layout()
    disp.figure_.savefig("tile-confusion.png", dpi=150, bbox_inches="tight")
    plt.close(disp.figure_)

    # TODO 5: Create a results table from X_test.copy().
    # Add tile IDs with data.loc[X_test.index, "tile_id"], actual labels,
    # and predictions. Filter the rows where actual != predicted and print them.
    results = X_test.copy()
    results["tile_id"] = data.loc[X_test.index, "tile_id"]
    results["actual"] = y_test
    results["predicted"] = preds

    misclassified = results[results["actual"] != results["predicted"]]
    print(f"\nMisclassified rows ({len(misclassified)}):")
    print(misclassified[["tile_id", *FEATURE_COLUMNS, "actual", "predicted"]])


if __name__ == "__main__":
    main()
