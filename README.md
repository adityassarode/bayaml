# Bayaml

**From CSV to model in one sentence.** Bayaml is a Python library for machine learning on tables. Give it a prepared CSV and tell it what to predict. It splits the data, trains a scikit-learn model and evaluates it locally. The rule-based language parser runs without an API key.

[Documentation](https://adityassarode.github.io/bayaml/) · [Visual examples](https://adityassarode.github.io/bayaml/gallery.html) · [Try the bike demo](https://adityassarode.github.io/bayaml/bikes.html) · [Source code](https://github.com/adityassarode/bayaml/tree/main/examples/) · [Issues](https://github.com/adityassarode/bayaml/issues)

[![Bayaml runs “Estimate rentals with a random forest” on bikes.csv. A chart of test predictions highlights a mean of 806 rentals for the August 2012 test hours at 6 PM.](https://raw.githubusercontent.com/adityassarode/bayaml/main/media/bikes.webp)](https://adityassarode.github.io/bayaml/bikes.html)

[Switch between two recorded models](https://adityassarode.github.io/bayaml/bikes.html) or [run the Python scripts](https://github.com/adityassarode/bayaml/tree/main/examples/bikes). The chart groups predictions by month and hour using [Hadi Fanaee-T’s Bike Sharing data](https://doi.org/10.24432/C5W894) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Installation

The examples here use features added since the PyPI 0.1.6 release. For the current API, use Python 3.9 or newer in a virtual environment and install from the repository.

```bash
git clone https://github.com/adityassarode/bayaml.git
cd bayaml
python -m pip install -e .
python -m bayaml info
```

For the published release, use `python -m pip install bayaml`. See the [installation guide](https://adityassarode.github.io/bayaml/installation.html) for optional dependencies.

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

[Run the complete example](https://github.com/adityassarode/bayaml/tree/main/examples/gallery) to print the steps and confusion matrix, then open `iris.pdf` to inspect the report.

## With and without Bayaml

Both paths start from the same prepared CSV. Direct scikit-learn code specifies the split, estimator and fit separately. Bayaml reads the instruction, performs those steps and adds an evaluation report. The fitted estimator and predictions stay accessible through `project.context`.

### Predict a sale price

[![Two implementations produce the same first estimate of $138,414 and agree on all 586 held-out homes.](https://raw.githubusercontent.com/adityassarode/bayaml/main/media/homes-compare.png)](https://github.com/adityassarode/bayaml/tree/main/examples/housing)

[Browse the historical sales](https://adityassarode.github.io/bayaml/housing.html) · [Run both scripts](https://github.com/adityassarode/bayaml/tree/main/examples/housing)

### Classify late arrivals

[![A random forest trained on JFK departures gives identical predictions on all 5,762 test flights in both implementations.](https://raw.githubusercontent.com/adityassarode/bayaml/main/media/flight-code.png)](https://github.com/adityassarode/bayaml/tree/main/examples/comparison)

The flight example uses information available at departure. Matching the direct implementation checks the workflow. Both models still missed 509 late flights.

### Estimate power output

[![The instruction names megawatts as the target and reserves a quarter of the observations. Both regressors returned the same 2,392 test estimates.](https://raw.githubusercontent.com/adityassarode/bayaml/main/media/power-code.png)](https://github.com/adityassarode/bayaml/tree/main/examples/comparison)

[Prepare both datasets and verify every prediction](https://github.com/adityassarode/bayaml/tree/main/examples/comparison) · [Read the comparisons](https://adityassarode.github.io/bayaml/gallery.html)

## Check the plan before training

[![plan_workflow prints the classifier, target column, test fraction and seed for the JFK example.](https://raw.githubusercontent.com/adityassarode/bayaml/main/media/plan-code.png)](https://github.com/adityassarode/bayaml/blob/main/examples/comparison/inspect_plan.py)

The file preview runs before the CSV is opened. Inspect the choices, then pass the plan to `project.execute_workflow(plan)`. [See the supported vocabulary](https://adityassarode.github.io/bayaml/automode.html).

## Change one choice at a time

[![The same bike rental example fits a random forest or linear regression by changing the model in the instruction.](https://raw.githubusercontent.com/adityassarode/bayaml/main/media/bike-methods.png)](https://github.com/adityassarode/bayaml/tree/main/examples/bikes)

The [interactive chart](https://adityassarode.github.io/bayaml/bikes.html) shows how each model represents the morning and evening peaks. The example uses recorded weather and a random split of historical hours.

## Choose what mistakes cost

In the Scania truck maintenance example, missing a fault costs as much as 50 unnecessary inspections. Bayaml uses validation results to choose when to flag a truck. You can change the cost ratio and review the tradeoff without fitting the model again.

[![The tuned decision rule catches 97 additional faults and raises 519 additional false alarms on the Scania test set.](https://raw.githubusercontent.com/adityassarode/bayaml/main/media/policy-code.png)](https://github.com/adityassarode/bayaml/tree/main/examples/maintenance)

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

For a continuous target, use regression. Here the candidate models share three validation folds and the final test rows stay separate.

[![Compare linear regression with a random forest and inspect the mean validation R² on the diabetes dataset.](https://raw.githubusercontent.com/adityassarode/bayaml/main/media/search-code.png)](https://github.com/adityassarode/bayaml/blob/main/examples/gallery/search.py)

## Use the command line

```bash
bayaml plan "Use flowers.csv and classify species with a random forest, 80/20 split"
bayaml registry list-models
bayaml leaderboard --workspace runs
```

`bayaml plan` prints JSON without reading the CSV or fitting a model. For recurring jobs, see the [YAML guide](https://adityassarode.github.io/bayaml/cli.html) for `bayaml run` and `bayaml automl`.

[![A YAML training configuration and the terminal output from running it against flowers.csv.](https://raw.githubusercontent.com/adityassarode/bayaml/main/media/yaml-code.png)](https://github.com/adityassarode/bayaml/tree/main/examples/gallery)

[Generate the CSV and run the configuration](https://github.com/adityassarode/bayaml/tree/main/examples/gallery). Your tracker identifier will differ.

## Explore further

| I want to… | Guide |
| --- | --- |
| Inspect individual customer churn predictions | [Classification example](https://adityassarode.github.io/bayaml/gallery.html#customer-churn) |
| Prepare features and prevent leakage | [Data preparation](https://adityassarode.github.io/bayaml/introduction.html) |
| Control individual steps or register a model | [Developer guide](https://adityassarode.github.io/bayaml/developer.html) |
| Interpret a report or debug a failed run | [Troubleshooting](https://adityassarode.github.io/bayaml/troubleshooting.html) |
| Serve predictions or convert to ONNX | [Deployment](https://adityassarode.github.io/bayaml/deployment.html) |
| Run tests or build documentation | [Contributing](https://github.com/adityassarode/bayaml/blob/main/CONTRIBUTING.md) |

Created by [Aditya Sarode](https://github.com/adityassarode). Distributed under the [MIT license](https://github.com/adityassarode/bayaml/blob/main/LICENSE).
