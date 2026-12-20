# Week 2 | Machine Learning Fundamentals

**Time:** 10 hours, including the mentor session.  
**Goal:** Inspect a labeled dataset with pandas, train a simple classifier using scikit-learn, and evaluate its predictions on unseen data.

## 1. Set up and work through the essentials

| Activity | Time |
|---|---:|
| Setup, supervised learning and classification basics | 1 hour |
| Pandas, data exploration and class counts | 2 hours |
| Train-test split and first classifier | 2 hours |
| Confusion matrix and error analysis | 1.5 hours |
| Tile classification assignment | 2.5 hours |
| Mentor session and review | 1 hour |

Last week, you represented images as arrays and highlighted edges. This week, you will use rows of numerical measurements as input to a classifier. In Week 3, you will learn to extract features from actual tile images and train an SVM.

### Option A: Start in a browser

1. Download the [guided notebook](week02_ml_fundamentals.ipynb). On GitHub, open the file and select **Download raw file**.
2. In Google Colab, choose **File > Upload notebook** and select it. You can also use Jupyter if you already have it.
3. Run the cells in order. The notebook uses the Iris dataset included with scikit-learn, so you do not need to download a separate dataset for the guided example. Follow its installation note if an import fails.
4. For the assignment, upload the starter script and the practice CSV using Colab's Files pane. See the [assignment](ASSIGNMENT.md) for the command.

### Option B: Set up Python locally

Download or clone the resource pack, then open a terminal in `Week-02`. The example trains a classifier on the built-in Iris dataset and saves a confusion matrix for inspection.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe examples/train_classifier.py --save iris-confusion.png
```

If the first command is unavailable and you have the Windows Python launcher, use `py -m venv .venv`.

**macOS or Linux**

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python examples/train_classifier.py --save iris-confusion.png
```

The [requirements file](requirements.txt) includes pandas for tabular data, scikit-learn for training and evaluation, and Matplotlib for plots. A CPU runtime is enough.

## 2. Watch these video sections and code along

| Topic | Watch | What to practice |
|---|---|---|
| Pandas and loading data | [Corey Schafer: Getting Started with Data Analysis](https://www.youtube.com/watch?v=ZyhVh-qRZPA). Focus on loading a CSV, inspecting rows, and reading the shape. Skip the installation section if your setup already works. | Load the supplied tile CSV using `pd.read_csv()` and inspect `head()` and `shape`. |
| DataFrames and feature selection | [Corey Schafer: DataFrame and Series Basics](https://www.youtube.com/watch?v=zmdjNSmRXF4). Focus on selecting columns and rows. | Select two numeric columns into a DataFrame and the class column into a Series. |
| Class counts | [Corey Schafer: Grouping and Aggregating](https://www.youtube.com/watch?v=txMdrV1Ut64&t=471s), 7:51–12:30. Focus on `value_counts()`. | Count each class in the practice dataset. |
| Training and testing | [codebasics: Training and Testing Data](https://www.youtube.com/watch?v=fwY9Qv96DJY). Focus on why we split data and how to use `train_test_split`. The video uses regression to demonstrate the split; we will apply the same idea to classification. | Reserve 25% of the rows for testing with a fixed random seed. |
| Classification | [StatQuest: Decision and Classification Trees](https://www.youtube.com/watch?v=_L39rN6gz7Y), 0:18–3:16 and 15:12–end. Focus on decision rules, prediction, and overfitting. | Train a shallow decision tree with `fit()` and use `predict()` on the test rows. |
| Evaluating predictions | [StatQuest: The Confusion Matrix](https://www.youtube.com/watch?v=Kdsp6soqA7o), 0:24–6:20. Focus on interpreting counts, especially the three-class example from 4:47. | Build a matrix and identify two misclassified rows. |

For an additional Python code-along, watch [codebasics: Decision Tree](https://www.youtube.com/watch?v=PHxYNGo8NcI). Focus on creating the classifier, calling `fit()`, and making predictions. The video also discusses encoding categorical features; our practice measurements are already numeric.

Work through the relevant sections and pause to code along. You will use the same three-step pattern in the rest of this project: prepare features, train on labeled data, and evaluate on unseen examples.

## 3. Practice with a classifier

1. Work through the [guided notebook](week02_ml_fundamentals.ipynb) using Iris flower measurements. Answer the short check questions as you go.
2. Read the commented [classifier example](examples/train_classifier.py) and inspect the generated confusion matrix.
3. Complete the [assignment](ASSIGNMENT.md) using the [starter file](exercises/train_tile_classifier.py) and [practice dataset](sample_data/tile_measurements.csv).

The practice CSV contains synthetic measurements for clean, cracked, and blowhole tiles. Its overlapping classes allow you to examine prediction mistakes. It is a teaching dataset. Real magnetic-tile features and the FlawSense classifier come in Week 3.

## Quick references

- [Pandas: reading and writing tabular data](https://pandas.pydata.org/docs/getting_started/intro_tutorials/02_read_write.html) for loading CSV files.
- [Pandas: selecting data](https://pandas.pydata.org/docs/getting_started/intro_tutorials/03_subset_data.html) for choosing feature columns.
- [Scikit-learn: train_test_split](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html) for test size, random seed, and stratification.
- [Scikit-learn: DecisionTreeClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html) for the simple model.
- [Scikit-learn: confusion_matrix](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html) for interpreting actual and predicted classes.
