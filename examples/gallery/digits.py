from sklearn.datasets import load_digits

from bayaml import Project

digits = load_digits(as_frame=True).frame.rename(columns={"target": "digit"})
project = Project(digits, target="digit", seed=42, workspace="runs")
metrics = project.train_and_evaluate("random_forest_classifier")

_, X_test, _, actual = project.context.get_split_data()
results = actual.to_frame().assign(predicted=project.context.get_predictions())
errors = results.query("digit != predicted")
print(errors.query("digit == 8"))
