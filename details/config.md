# Load a training configuration

From the repository root, generate the input file and run the [included YAML job](../examples/gallery/train.yaml).

```bash
python examples/e2e_train_eval_export.py
bayaml run examples/gallery/train.yaml
```

The first command writes `flowers.csv` and `iris.pdf` in the current directory. Keep that directory as the working directory when running the YAML job. The required keys are `data_path`, `target`, and `model`.

Use the same file from Python when you need access to the estimator after training.

```python
from bayaml import Project

project = Project.from_config("examples/gallery/train.yaml")
print(project.run()["confusion_matrix"])
```

See the [CLI guide](https://adityassarode.github.io/bayaml/cli.html) for estimator parameters, comparison grids, workspaces, and JSON support.
