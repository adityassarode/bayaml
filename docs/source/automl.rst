Compare models with cross-validation
=====================================

A deeper forest can fit more detail, but will it improve predictions on
new rows? Compare it with a linear regression on the same validation
folds. Set aside a final test set before you start the search.

Run a parameter search
----------------------

This example uses a continuous measure of disease progression from
scikit-learn’s diabetes dataset. Of 442 observations, 353 go into model
selection and 89 stay out of the search.

.. literalinclude:: ../../examples/gallery/search.py
   :language: python

.. image:: ../../media/search-code.png
   :alt: The mean validation R² was 0.483 for linear regression and 0.465 for the best random forest.
   :width: 100%

The forest has two candidate depth settings. The search evaluates
three configurations across three folds for nine fits. The leaderboard
keeps the best settings for each model family. In this run, the linear
model ranked first. A leaderboard entry contains settings and scores.
You still need to fit the chosen estimator on all 353 training rows.

Inspect variation across folds
------------------------------

Continue in the same session. Check the individual fold scores before
drawing conclusions from a small difference in means.

.. code-block:: python

   winner = result["leaderboard"][0]
   print(winner["model"], winner["params"])
   for row in result["leaderboard"]:
       cv = result["cv_results"][row["model"]]
       print(row["model"], [round(f["r2"], 3) for f in cv["fold_metrics"]])
       print("Standard deviation", round(row["std_metrics"]["r2"], 3))

``cv_results`` holds the selected configuration for each candidate.
Scalar metrics present in every fold have means and standard deviations.
For classification, individual confusion matrices stay in ``fold_metrics``.

Evaluate the selected model
---------------------------

Supply the original split to a fresh project. This keeps the final
evaluation on exactly the 89 rows reserved before model selection.

.. code-block:: python

   from bayaml import Project

   final = Project(data, target="target", seed=42, workspace="runs")
   final.context.set_split_data(
       train.drop(columns="target"), test.drop(columns="target"),
       train["target"], test["target"],
   )
   final.model.create(winner["model"], **winner["params"])
   scores = final.run()
   print("Test R²", round(scores["r2"], 3))
   print("Test MAE", round(scores["mae"], 2))

Avoid tuning again based on these test results. If you use the test set
to change the design, reserve fresh observations for a final evaluation.

How scores are computed
-----------------------

* **Classification** uses shuffled, stratified folds and ranks by mean
  accuracy. At least two classes must each have at least two observations.
  The smallest class limits the fold count. For different costs per error,
  see :doc:`thresholds`.
* **Regression** uses shuffled folds and ranks by mean R². A negative
  score means the model did worse than predicting the mean of the validation
  targets. At least four rows are required so every fold has two test rows.
* **Search** uses five folds by default and reduces the count for small
  datasets. Check ``cv["folds"]`` for the actual number. Grid search tries
  every parameter combination. ``search_type="random"`` samples up to ten
  combinations per grid using the seed.
* **Preprocessing** belongs inside the estimator if it learns from data.
  Register a :doc:`pipeline <developer>` so each fold learns its own
  transformations. Use a custom validation loop for grouped or time-ordered data.

The function accepts a DataFrame or local CSV, JSON, or Excel path.
Use ``workspace="runs"`` to save the comparison under ``runs/``.
The mapping-based ``bayaml(data, target, config)`` and
:doc:`CLI comparison <cli>` use the same search engine.
