# Run steps in dependency order

Use `project.pipeline` when you want to assemble named steps yourself. Each callback receives the shared context. Add explicit dependencies to order operations. The phase describes a step and enables checks for training and evaluation prerequisites.

```python
from sklearn.datasets import load_iris
from bayaml import Project
from bayaml.orchestration import Phase

project = Project(load_iris(as_frame=True).frame, target="target")
pipeline = project.pipeline
pipeline.add_step("split", Phase.SPLIT, lambda ctx: project.split.train_test())
pipeline.add_step(
    "create", Phase.TRAIN,
    lambda ctx: project.model.create("svm_classifier"), depends_on="split",
)
pipeline.add_step(
    "fit", Phase.TRAIN, lambda ctx: project.model.train(), depends_on="create",
)
pipeline.add_step(
    "score", Phase.EVALUATE,
    lambda ctx: project.evaluate.classification(), depends_on="fit",
)
pipeline.run()
print(project.context.get_metrics()["confusion_matrix"])
```

Training caches test predictions, so scoring can follow it directly. The executor rejects dependency cycles, emits [step events](hooks.md), and locks the context after a successful run. Create a fresh project for another experiment. Use the [tracker](https://adityassarode.github.io/bayaml/architecture.html) to persist custom results.
