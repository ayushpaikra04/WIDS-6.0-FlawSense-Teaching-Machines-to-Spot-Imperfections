"""Week 2 starter. Complete the five TODO steps in main."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path)
    args = parser.parse_args()

    if not args.csv_file.is_file():
        parser.error(f"Dataset not found: {args.csv_file}")

    data = pd.read_csv(args.csv_file)
    print(data.head())

    # TODO 1: Print the shape, missing-value counts, and class counts.

    # TODO 2: Select the numeric measurement columns as X and the label as y.
    # Keep tile_id out of X so the model learns from measurements.

    # TODO 3: Make the stratified train-test split and fit the decision tree.
    # Use the test size, seed and max_depth specified in ASSIGNMENT.md.

    # TODO 4: Predict the test labels and print test accuracy.
    # Plot the confusion matrix with labels=["clean", "crack", "blowhole"].
    # Hint: use ConfusionMatrixDisplay.from_predictions and save its figure_
    # to "tile-confusion.png", then close it with plt.close().

    # TODO 5: Create a results table from X_test.copy().
    # Add tile IDs with data.loc[X_test.index, "tile_id"], actual labels,
    # and predictions. Filter the rows where actual != predicted and print them.

    print("Loaded dataset. Complete the TODO steps to train and evaluate the model.")


if __name__ == "__main__":
    main()
