# Run a classification experiment

Install Bayaml with `pip install bayaml` ([installation guide](https://adityassarode.github.io/bayaml/installation.html)). This example uses a pandas DataFrame bundled with scikit-learn.

```python
from sklearn.datasets import load_iris
from bayaml import Project

data = load_iris(as_frame=True).frame
project = Project(data, target="target", workspace="runs")
metrics = project.train_and_evaluate("random_forest_classifier")
print(metrics["confusion_matrix"])
print(project.context.get_predictions()[:5])
```

The matrix counts actual classes by row and predicted classes by column. The predictions follow test-set order. Use `project.context.get_split_data()` to retrieve the matching features and labels.

For a worked analysis of individual mistakes, follow the [digits tutorial](https://adityassarode.github.io/bayaml/quickstart.html).
