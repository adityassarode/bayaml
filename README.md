<img src="https://raw.githubusercontent.com/adityassarode/bayaml/main/docs/source/_static/bayaml.png" alt="Bayaml logo" width="88">

# Bayaml

**Train a model with one sentence.** Bayaml is a Python library for machine learning on tables. Give it a CSV and tell it what to predict. It splits the data, trains a scikit-learn model and tests it locally.

[Documentation](https://adityassarode.github.io/bayaml/) · [Explore the housing demo](https://adityassarode.github.io/bayaml/housing.html) · [Compare the Python scripts](https://github.com/adityassarode/bayaml/tree/main/examples/housing) · [Issues](https://github.com/adityassarode/bayaml/issues)

![Bayaml turns the instruction “Estimate price with a random forest” into a model that estimates $138,414 for the first test home in Ames.](https://raw.githubusercontent.com/adityassarode/bayaml/main/media/intro.png)

Want to predict which customers might cancel? Use classification. Need an estimate of hourly bike rentals? Use regression. [Try both tasks](https://github.com/adityassarode/bayaml/tree/main/examples/nlp) with a local, rule-based parser. No API key is required. You can inspect the plan before training, compare models on the same validation folds or configure a repeatable workflow in YAML.

## Installation

Use Python 3.9 or newer. To install the published package, run the following in a virtual environment.

```bash
python -m pip install bayaml
python -m bayaml info
```

The examples below use the current source API. If your release lacks `tune_threshold`, `plan_workflow` or `compare_models`, install from the repository root with `python -m pip install -e .`.

## Start with a question

Can four flower measurements predict the species? The data ships with scikit-learn. The parser runs locally and requires no API key.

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

Review the plan before executing it. Auto Mode recognizes a [documented vocabulary](https://adityassarode.github.io/bayaml/automode.html). It may ignore unsupported phrases. Use trusted instructions, especially when loading a URL or writing a file.

## Choose what mistakes cost

In the Scania truck maintenance example, missing a fault costs as much as 50 unnecessary inspections. Bayaml uses validation results to choose when to flag a truck. You can change the cost ratio and review the tradeoff without fitting the model again.

[Run the benchmark](https://github.com/adityassarode/bayaml/tree/main/examples/maintenance) · [Choose your own costs](https://adityassarode.github.io/bayaml/thresholds.html)

## Choose the estimator yourself

For repeatable experiments, specify the task, split, seed, and estimator parameters. Each project owns one split. The fitted model and test predictions remain accessible after evaluation.

```python
from bayaml import Project
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True).frame
experiment = Project(data, target="target", seed=42, workspace="runs")
metrics = experiment.train_and_evaluate(
    "random_forest_regressor",
    task="regression",
    test_size=0.2,
    model_params={"n_estimators": 100, "max_depth": 5},
)
print(round(metrics["mae"], 2))
print(experiment.context.get_predictions()[:3])
```

The tracker records the run in `runs/tracking/<run_id>/run.json`. For your own data, replace the DataFrame with a local CSV path. Supply numeric features and handle missing values before manual training.

## Compare models on the training rows

```python
from bayaml import compare_models
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

df = load_iris(as_frame=True).frame
train, test = train_test_split(df, test_size=0.2, stratify=df.target, random_state=42)
search = compare_models(
    train, target="target", folds=5, seed=42, workspace="runs",
    models=["svm_classifier", "random_forest_classifier"],
)
for candidate in search["leaderboard"]:
    print(candidate["model"], f"{candidate['score']:.1%}")
```

The leaderboard ranks mean validation accuracy for classification and mean R² for regression. Fit the chosen configuration on the training rows before evaluating it once on `test`. [Read the full walkthrough](https://adityassarode.github.io/bayaml/automl.html).

## Use the command line

```bash
bayaml plan "Use flowers.csv and classify species with a random forest, 80/20 split"
bayaml registry list-models
bayaml leaderboard --workspace runs
```

`bayaml plan` prints JSON without reading the CSV or fitting a model. For recurring jobs, see the [YAML guide](https://adityassarode.github.io/bayaml/cli.html) for `bayaml run` and `bayaml automl`.

## Explore further

| I want to… | Guide |
| --- | --- |
| Prepare features and prevent leakage | [Data preparation](https://adityassarode.github.io/bayaml/introduction.html) |
| Control individual steps or register a model | [Developer guide](https://adityassarode.github.io/bayaml/developer.html) |
| Interpret a report or debug a failed run | [Troubleshooting](https://adityassarode.github.io/bayaml/troubleshooting.html) |
| Serve predictions or convert to ONNX | [Deployment](https://adityassarode.github.io/bayaml/deployment.html) |
| Run tests or build documentation | [Contributing](https://github.com/adityassarode/bayaml/blob/main/CONTRIBUTING.md) |

Created by [Aditya Sarode](https://github.com/adityassarode). Distributed under the [MIT license](https://github.com/adityassarode/bayaml/blob/main/LICENSE).
