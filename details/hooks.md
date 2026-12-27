# Observe pipeline steps

Register a callback before calling `project.pipeline.run()` in the [pipeline example](orchestration.md).

```python
from bayaml.hooks import EventType, HookManager

def trace(event):
    print(event["phase"], event["step"])

HookManager.register(EventType.AFTER_STEP, trace)
```

The pipeline executor sends `BEFORE_STEP` and `AFTER_STEP` events around each successful step. Each payload contains the phase string and the step name. Direct calls such as `project.train_and_evaluate()` use a different execution path and do not emit those events.

Registrations are shared within the Python process. Calling `HookManager.clear()` removes every registered callback, including callbacks added by other components.
