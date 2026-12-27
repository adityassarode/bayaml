# Contributing to Bayaml

## Local setup

```bash
git clone https://github.com/adityassarode/bayaml.git
cd bayaml
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,docs]"
```

In PowerShell use `.venv\Scripts\Activate.ps1` to activate the environment.

## Check your changes

```bash
python -m pytest
python -m pytest --cov=bayaml
python -m sphinx -W -b html docs/source docs/build/html
python -m build
```

Use small local datasets in tests. The test fixture runs each case in a temporary directory so reports, trackers, and deployment files stay out of the checkout. For a bug fix, add a test that reproduces the original failure. For a public API change, update the relevant guide and run its examples.

## Issues and pull requests

Include the Python and Bayaml versions, a minimal example with synthetic data, expected behavior, and actual output. Remove credentials and private data from logs. Describe the change and list the checks you ran. Keep reviews respectful and focused on the code.

## Branches and review

Fork the repository and branch from `dev` using `feature/` or `fix/`. Keep `main` stable and submit changes through a pull request. Include unit, edge case, and failure tests. Flag breaking changes and provide before-and-after benchmarks for performance work.

Follow PEP 8, type public APIs, and document public classes and methods. Run `make format` and review its changes before submitting. Keep business logic out of the CLI and avoid side effects at import time.

## Extensions

Keep orchestration independent of the model framework. Implement new backends with `BaseBackend` under `bayaml/integrations/` and register their models through the integration registry. Add tests and a runnable guide. For application plugins, use [explicit plugin registration](details/plugins.md). For a custom scikit-learn estimator or pipeline, follow the [developer guide](https://adityassarode.github.io/bayaml/developer.html).

## Security and releases

Report vulnerabilities privately to [security@bayaml-framework.org](mailto:security@bayaml-framework.org). Keep sensitive details out of public issues.

Maintainers review compatibility, architecture, tests, and documentation. Bayaml follows semantic versioning. Contributions are licensed under the [MIT license](LICENSE).
