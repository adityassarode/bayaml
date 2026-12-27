# Register an application plugin

`PluginRegistry` stores plugin instances by name in the current Python process. Register each instance explicitly. Calling `load_plugins()` lists registered names in sorted order.

```python
from bayaml.plugins import BasePlugin, PluginRegistry, load_plugins

class ExperimentNotes(BasePlugin):
    name = "experiment_notes"

PluginRegistry.register(ExperimentNotes())
print(load_plugins())
```

Reusing a name replaces its previous instance. The loader does not scan installed packages or invoke the plugin’s `register()` method. Call your initialization code explicitly.

To make a scikit-learn estimator available for training and comparison, use the separate [model registration API](https://adityassarode.github.io/bayaml/developer.html).
