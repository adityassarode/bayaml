# Meet Bayaml

[First look](intro.png) · [Explore historical sales](../docs/source/_extra/housing.html) · [Reproduce the predictions](../examples/housing)

# Cost-sensitive classification

[Held-out results](threshold.png) · [Validation costs](threshold-costs.png) · [Reproduce the comparison](../examples/maintenance)

# Bayaml with and without handwritten training code

[Classification](comparison-python.png) · [Regression](comparison-regression.png) · [Compare every prediction](../examples/comparison)

## Customer churn and bike rentals

[See the NLP example](nlp.png) · [Inspect the Python code and output](churn.png) · [Run both examples](../examples/nlp)

These screenshots come from a walkthrough of recorded Bayaml runs. The Python package prints the metrics shown in the output pane.

## Iris model comparison

The screenshots show a run on scikit-learn’s Iris dataset. The linked PDF is ready for a document post. The standalone HTML report includes the data needed to switch views offline.

1. [Workflow](workflow.png) shows the instruction and its ordered execution plan.
2. [Comparison](comparison.png) ranks three models using five stratified folds on 120 training rows.
3. [Evaluation](evaluation.png) shows predictions on 30 held-out rows. One versicolor was classified as virginica.

[Download the three-page PDF](bayaml-iris.pdf) · [Open the report](https://adityassarode.github.io/bayaml/bayaml-report.html) · [Logo](../docs/source/_static/bayaml.png)

## Reproduce the figures

From the repository root, use an environment with Bayaml installed in editable mode.

```bash
python examples/portfolio.py
python -m pip install playwright
python -m playwright install chromium
python examples/capture_report.py
```

The capture script writes to `portfolio/` and accepts `--chromium` for an installed browser. Review the regenerated numbers before sharing. Scores can vary with library versions.
