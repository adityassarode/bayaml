# Bayaml developer notes

Bayaml is a Python library for building, comparing, and evaluating scikit-learn models on tabular data. Start with the [documentation](https://adityassarode.github.io/bayaml/) for the current user guides and the [Python API](https://adityassarode.github.io/bayaml/api.html) for installed method signatures.

These notes cover the lower-level interfaces in this checkout.

| Goal | Guide |
| --- | --- |
| Fit a model and inspect its predictions | [Quickstart](quickstart.md) |
| Repeat a job with the same settings | [Configuration](config.md) |
| Run steps in dependency order | [Orchestration](orchestration.md) |
| Observe a pipeline step | [Hooks](hooks.md) |
| Wrap an operation with callbacks | [Middleware](middleware.md) |
| Register application extensions | [Plugins](plugins.md) |

The [v2 design proposal](v2_architecture.md) records earlier design ideas. Several interfaces in that document differ from the current implementation.
