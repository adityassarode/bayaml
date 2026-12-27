<p align="center">
  <img src="https://raw.githubusercontent.com/adityassarode/bayaml/main/docs/source/_static/bayaml.png" alt="Bayaml logo" width="120" height="120">
</p>

<h1 align="center">Bayaml</h1>

Bayaml brings model training, comparison, and evaluation into one workflow. It keeps the data split, fitted model, predictions, and metrics together, so you can trace errors back to individual rows instead of relying only on an overall score. Build workflows in Python, save them in YAML, or describe a task in plain English and review the plan before running it. For classification tasks, you can tune decision thresholds based on the cost of missed cases and false alarms.

[Quickstart](https://adityassarode.github.io/bayaml/quickstart.html) · [Documentation](https://adityassarode.github.io/bayaml/) · [Examples](https://adityassarode.github.io/bayaml/gallery.html) · [Python API](https://adityassarode.github.io/bayaml/api.html) · [GitHub](https://github.com/adityassarode/bayaml)

## Install

```bash
pip install bayaml
```

This installs the Python library and the `bayaml` command from [PyPI](https://pypi.org/project/bayaml/). Use Python 3.9 or newer. If you have an older release, run `pip install --upgrade bayaml` to get the APIs used below.

[Installation guide](https://adityassarode.github.io/bayaml/installation.html) · [Optional dependencies](https://adityassarode.github.io/bayaml/installation.html#optional-dependencies)

## Which digits did the model misread?

Each row in scikit-learn’s digits dataset contains 64 pixel values and the digit a person wrote. Train a random forest on a pandas DataFrame, then pair its predictions with the labels of the held-out rows.

```python
from sklearn.datasets import load_digits

from bayaml import Project

digits = load_digits(as_frame=True).frame.rename(columns={"target": "digit"})
project = Project(digits, target="digit", seed=42, workspace="runs")
metrics = project.train_and_evaluate("random_forest_classifier")

_, X_test, _, actual = project.context.get_split_data()
results = actual.to_frame().assign(predicted=project.context.get_predictions())
errors = results.query("digit != predicted")
print(errors.query("digit == 8"))
```

In this run, the test set contained 35 handwritten 8s. The forest read three as 1s and two as 7s. The row numbers in the output let you look up the exact inputs in `X_test`.

[![Five test images labeled 8, with the forest’s predictions of 1, 7, 1, 1, and 7 and their original row numbers.](https://raw.githubusercontent.com/adityassarode/bayaml/main/media/digits.png)](https://adityassarode.github.io/bayaml/quickstart.html)

[Recreate the plot](https://github.com/adityassarode/bayaml/tree/main/examples/gallery) · [Read the confusion matrix](https://adityassarode.github.io/bayaml/output_styles.html) · [Use your own data](https://adityassarode.github.io/bayaml/introduction.html)

The fitted scikit-learn estimator is available through `project.context.get_model()`. Bayaml writes the run’s settings and metrics to `runs/tracking/<run_id>/run.json`. Keep the estimator and input data separately if you need them later.

## Preview an English instruction

The language interface turns recognized phrases into an ordered plan. Check the target, model, split, and output paths before executing it. This example uses another built-in dataset and writes an evaluation report.

```python
from sklearn.datasets import load_iris

from bayaml import Project

flowers = load_iris(as_frame=True).frame.rename(columns={"target": "species"})
project = Project(flowers, workspace="runs")
plan = project.plan_workflow(
    "Classify species with an SVM, hold out 20%, seed 42, evaluate as dict"
)
for step in plan.steps:
    print(step.name, step.params)

result = project.execute_workflow(plan)
print(result["metrics"]["confusion_matrix"])
project.export.pdf.to_pdf("iris.pdf")
```

You can also preview a file-based plan before the data arrives. The following command prints JSON without opening the file.

```bash
bayaml plan "Use jfk.csv. Classify late with a random forest. Hold out 20%. Seed 42."
```

[![Flight plan showing the target late, random forest classifier, test fraction and seed before training.](https://raw.githubusercontent.com/adityassarode/bayaml/main/media/plan-code.png)](https://github.com/adityassarode/bayaml/blob/main/examples/comparison/inspect_plan.py)

The parser can ignore unsupported wording. Review the [supported vocabulary and defaults](https://adityassarode.github.io/bayaml/automode.html) and execute only trusted instructions. Use a [scikit-learn pipeline](https://adityassarode.github.io/bayaml/developer.html) for transformations that must learn from training rows alone.

## Compare models before choosing one

Does a random forest improve on linear regression? Reserve the final test set first. Bayaml evaluates both candidates on the same training folds and tries two depths for the forest.

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

from bayaml import compare_models

data = load_diabetes(as_frame=True).frame
train, test = train_test_split(data, test_size=0.2, random_state=42)
search = compare_models(
    train, target="target", task="regression", folds=3, seed=42,
    models=["linear_regression", "random_forest_regressor"],
    param_grids={"random_forest_regressor": {"max_depth": [3, 6]}},
    workspace="runs",
)
for row in search["leaderboard"]:
    print(row["model"], row["params"], round(row["score"], 3))
```

[![The linear model had a mean validation R² of 0.483 and the best forest had 0.465 on the same three folds.](https://raw.githubusercontent.com/adityassarode/bayaml/main/media/search-code.png)](https://adityassarode.github.io/bayaml/automl.html)

The leaderboard ranks regression models by mean validation R² and classifiers by mean validation accuracy. The search returns scores and settings. [Fit the selected configuration](https://adityassarode.github.io/bayaml/automl.html#evaluate-the-selected-model) on all training rows before evaluating it once on `test`.

## Decide when to raise an alert

In the Scania truck benchmark, a missed fault costs 500 penalty points and a false alarm costs 10. With that rule, catching more faults can justify extra inspections. `Project.tune_threshold()` chooses a cutoff using predictions from validation folds.

[![On 16,000 Scania test records, the tuned cutoff reduced missed faults from 106 to 9 and increased false alarms from 15 to 534.](https://raw.githubusercontent.com/adityassarode/bayaml/main/media/policy-code.png)](https://github.com/adityassarode/bayaml/tree/main/examples/maintenance)

The same fitted classifier caught 97 more faults and triggered 519 more false alarms. The penalty fell from 53,150 to 9,840 points. Use [`policy.with_costs()`](https://adityassarode.github.io/bayaml/thresholds.html) to explore another cost ratio on the validation results without refitting.

## Run a saved configuration

A YAML file records the dataset path, target, estimator, and split settings. In a new directory, create `flowers.csv` from scikit-learn’s built-in Iris data.

```python
from sklearn.datasets import load_iris

load_iris(as_frame=True).frame.to_csv("flowers.csv", index=False)
```

Save this as `train.yaml` beside the CSV.

```yaml
data_path: flowers.csv
target: target
task: classification
model: random_forest_classifier
test_size: 0.2
seed: 42
```

Run the job from that directory.

```bash
bayaml run train.yaml
```

[![Training a random forest from train.yaml prints a run identifier in the terminal.](https://raw.githubusercontent.com/adityassarode/bayaml/main/media/yaml-code.png)](https://adityassarode.github.io/bayaml/cli.html)

Bayaml trains the forest and prints a run ID. Find the metrics in `bayaml/tracking/<run_id>/run.json`. [Configure a separate workspace or run a parameter search](https://adityassarode.github.io/bayaml/cli.html).

## Compare Bayaml with direct scikit-learn

The Ames Housing example uses six features to estimate sale prices. Both scripts use the same split and random forest. They returned identical estimates for all 586 test homes.

[![Side-by-side Python implementations give the same first estimate of $138,414.](https://raw.githubusercontent.com/adityassarode/bayaml/main/media/homes-compare.png)](https://github.com/adityassarode/bayaml/tree/main/examples/housing)

The first home sold for $161,000. Both scripts underestimated its price by $22,586. [Inspect individual sales](https://adityassarode.github.io/bayaml/housing.html) or [verify all predictions](https://github.com/adityassarode/bayaml/tree/main/examples/housing).

| What do you want to do? | Start here |
| --- | --- |
| Compare rush-hour estimates across two models | [Interactive bike rentals](https://adityassarode.github.io/bayaml/bikes.html) |
| Check which customers a classifier missed | [Customer churn](https://adityassarode.github.io/bayaml/gallery.html#customer-churn) |
| Compare classification and regression code | [Flight delays and power output](https://github.com/adityassarode/bayaml/tree/main/examples/comparison) |
| Register an estimator, supply a split, or add a metric | [Developer guide](https://adityassarode.github.io/bayaml/developer.html) |
| Find run files and recover previous scores | [Experiment tracking](https://adityassarode.github.io/bayaml/architecture.html) |
| Export a fitted model for inference | [FastAPI and ONNX](https://adityassarode.github.io/bayaml/deployment.html) |

Created by [Aditya Sarode](https://github.com/adityassarode). [MIT license](https://github.com/adityassarode/bayaml/blob/main/LICENSE) · [Contributing](https://github.com/adityassarode/bayaml/blob/main/CONTRIBUTING.md) · [Report an issue](https://github.com/adityassarode/bayaml/issues)
