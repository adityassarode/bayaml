Compare models with cross-validation
====================================

Use the top-level ``bayaml`` function to compare estimators. This example
holds out a final test set before searching. The diabetes target is a
continuous measure of disease progression.

.. code-block:: python

   from sklearn.datasets import load_diabetes
   from sklearn.model_selection import train_test_split
   from bayaml import bayaml

   data = load_diabetes(as_frame=True).frame
   train, test = train_test_split(data, test_size=0.2, random_state=42)
   result = bayaml(train, target="target", config={
       "task": "regression",
       "models": ["linear_regression", "random_forest_regressor"],
       "folds": 3,
       "seed": 42,
       "param_grids": {"random_forest_regressor": {"max_depth": [3, 6]}},
   })
   winner = result["leaderboard"][0]
   print(winner["model"], winner["params"], winner["score"])

Fit the winning configuration on the training rows and score it once on
the untouched test rows.

.. code-block:: python

   from bayaml.registry import get_model

   model = get_model(winner["model"])(**winner["params"])
   if "random_state" in model.get_params():
       model.set_params(random_state=42)
   model.fit(train.drop(columns="target"), train["target"])
   print(model.score(test.drop(columns="target"), test["target"]))

Compare the same candidates with a named function
-------------------------------------------------

``compare_models`` accepts the search settings as keyword arguments. The
printed scores are mean validation R² values across the three folds.

.. image:: ../../media/search-code.png
   :alt: Linear regression scored 0.483 and the forest scored 0.465 in this run.
   :width: 100%

.. literalinclude:: ../../examples/gallery/search.py
   :language: python

How scores are computed
-----------------------

Classification uses stratified folds and ranks by mean accuracy.
Regression uses shuffled folds and ranks by mean R². Higher scores win.
R² can be negative when predictions are worse than the constant mean baseline.

The default request is five folds. Classification needs at least two classes
with two examples each. The smallest class limits the fold count. Regression
needs four or more rows so each validation fold can contain two observations.

The default grid search tries each parameter combination. Set
``search_type`` to ``"random"`` to sample up to ten combinations per grid.
Inspect ``result["cv_results"][winner["model"]]`` for individual
``fold_metrics`` and the scalar summaries ``mean_metrics`` and ``std_metrics``.
Confusion matrices stay with their individual folds.
