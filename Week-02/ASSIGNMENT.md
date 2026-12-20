# Week 2 assignment | Predict tile classes

Complete `exercises/train_tile_classifier.py` using `sample_data/tile_measurements.csv`.

Each row represents a simulated tile with three measurements and a known class. There are 150 rows (50 per class). These numbers are generated for practice and have no corresponding real tile photos.

| Column | Meaning |
|---|---|
| `tile_id` | A unique row identifier used to find examples |
| `edge_ratio` | Simulated fraction of pixels detected as edges (0–1) |
| `dark_ratio` | Simulated fraction of dark pixels (0–1) |
| `mean_brightness` | Simulated average grayscale intensity (0–255) |
| `label` | Known tile class (`clean`, `crack`, or `blowhole`) |

## Your task

1. Inspect the dataset: show its shape, missing-value counts, and how many examples belong to each class.
2. Select the three numeric columns as `X` and the class column as `y`. Keep `tile_id` out of the features; it exists to identify examples.
3. Use `train_test_split` with `test_size=0.25`, `random_state=42`, and `stratify=y`. Train a `DecisionTreeClassifier(max_depth=3, random_state=42)` using only the training rows.
4. Predict the test labels. Print accuracy and save a labeled confusion matrix as `tile-confusion.png` (actual classes on rows, predicted classes on columns).
5. Compare the actual and predicted labels and display the misclassified rows with their `tile_id` and feature values. Pick two incorrect predictions and explain a possible reason for each using the measurements or the overlap between classes.

Use the guided notebook and the commented Iris example if you get stuck. The same workflow applies to the supplied tile CSV. Keep the split and model settings fixed for the exercise so everyone can discuss comparable results.

## What to hand in

- Your completed Python script (or a notebook containing the equivalent steps).
- The confusion matrix PNG and the test accuracy.
- A short explanation (about 5–8 sentences) containing class counts, what the test accuracy means, two incorrectly predicted tile IDs with actual and predicted classes and a possible reason for each, and one limitation of the exercise.

## Check before sharing

From the Week-02 folder, use the Python environment you created in the learning guide.

- **Windows PowerShell:** `.\.venv\Scripts\python.exe exercises/train_tile_classifier.py sample_data/tile_measurements.csv`
- **macOS or Linux:** `./.venv/bin/python exercises/train_tile_classifier.py sample_data/tile_measurements.csv`
- **Google Colab:** Upload `train_tile_classifier.py` and `tile_measurements.csv`, edit and save the script in Colab's Files pane, then run `%run train_tile_classifier.py tile_measurements.csv` in a code cell. Download the resulting PNG and completed script from Files.

The split should contain 112 training rows and 38 test rows. All three classes should be present in both sets, and the confusion matrix counts should add up to 38. Incorrect predictions are expected. If your results differ, check your features, split, and model settings before discussing them in the mentor session.
