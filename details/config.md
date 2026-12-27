# Load a training configuration

Install Bayaml with `pip install bayaml`. In a new directory, create the sample data.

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

```bash
bayaml run train.yaml
```

Use the same file from Python when you need access to the estimator after training.

```python
from bayaml import Project

project = Project.from_config("train.yaml")
print(project.run()["confusion_matrix"])
```

See the [CLI guide](https://adityassarode.github.io/bayaml/cli.html) for estimator parameters, comparison grids, workspaces, and JSON support.
