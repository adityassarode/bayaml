# Wrap an operation with middleware

The middleware manager is a standalone helper. Your application decides when to call it. The example below prints the selected target before training and checks the model state afterward.

```python
from sklearn.datasets import load_iris
from bayaml import Project
from bayaml.middleware import BaseMiddleware, MiddlewareManager

class TraceTraining(BaseMiddleware):
    def before(self, context):
        print(context.get_target())

    def after(self, context):
        print(context.is_fitted)

project = Project(load_iris(as_frame=True).frame, target="target")
manager = MiddlewareManager()
manager.use(TraceTraining())
manager.before_all(project.context)
try:
    project.train_and_evaluate("svm_classifier")
finally:
    manager.after_all(project.context)
```

The manager runs `before` callbacks in registration order and `after` callbacks in reverse order. For events raised by the pipeline executor, see [hooks](hooks.md).
