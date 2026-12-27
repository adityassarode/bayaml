# Changelog

## 0.2.1

- Install Bayaml with `pip install bayaml` in the README, guides, and demos.
- Run the YAML examples in any writable directory with the package from PyPI.
- Download the example scripts separately when a walkthrough uses extra files.

This documentation release keeps the 0.2.0 API and dependencies.

## 0.2.0

- Preview English instructions with `Project.plan_workflow()` and `bayaml plan` before running a training job.
- Train a named estimator with `Project.train_and_evaluate()`. Inspect the split, predictions, metrics, and fitted estimator in the project context.
- Compare models and parameter grids on shared validation folds with `compare_models()`.
- Tune a binary decision threshold using the cost of missed cases and false alarms. Recalculate the decision rule without refitting the classifier.
- Configure workspaces and estimator parameters in Python or YAML.
- Follow the new [guides and runnable examples](https://adityassarode.github.io/bayaml/) for error analysis, model selection, and deployment.

## [0.1.0] - 2026-02-17

### Added
- Initial project structure
- Core ML project manager API
- Data loading (CSV, Excel, JSON, SQL)
- Data cleaning utilities
- Encoding utilities
- Scaling utilities
- Train/Test split
- Model training (classification, regression, neural networks)
- Evaluation metrics
- Visualization module
- Export system (CSV, Excel, JSON, PDF, DOCX, PNG, JPG)
- Pipeline orchestration engine (DAG-based)
- Hook system
- Middleware system
- Experiment tracker (local JSON-based)
- YAML config-driven workflows
- Plugin architecture (entry-point discovery)
- CLI interface
- State manager
- Logging system
- Validation system
- Metrics module
- Integration backends (sklearn, tensorflow, pytorch, scipy, statsmodels)
- Type support (`py.typed`)
- PyPI-ready packaging

---

## Roadmap

### Planned
- Parallel pipeline execution
- Advanced experiment metadata tracking
- Model registry support
- Plugin marketplace specification
- Distributed execution support
- REST API layer
- Web dashboard prototype
- Cloud storage integration

---

## [1.0.0] - Future

### Planned
- Stable public API
- Enterprise plugin SDK
- Remote experiment tracking server
- Model deployment utilities
- Production monitoring tools
- Full documentation portal

---

# Versioning Strategy

- MAJOR version when incompatible API changes are made
- MINOR version when functionality is added in a backward compatible manner
- PATCH version when backward compatible bug fixes are made

Example:

1.2.3
│ │ └── Patch
│ └──── Minor
└────── Major

---

# Notes

- Versions prior to 1.0.0 are considered experimental.
- API may change until stable release.
