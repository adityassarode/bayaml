Custom splits, estimators, and metrics
=======================================

You can use scikit-learn to define exactly how training works and keep
Bayaml’s evaluation and tracking. The example below supplies a split,
fits a scaler inside a pipeline, and records a custom metric.

Choose a starting point
-----------------------

.. list-table::
   :header-rows: 1

   * - Starting point
     - Call
     - Result
   * - A table and target
     - ``project.train_and_evaluate(model)``
     - Metrics and a finalized tracker
   * - A natural-language instruction
     - ``project.plan_workflow(text)``
     - Steps for review
   * - A reviewed plan
     - ``project.execute_workflow(plan)``
     - Metrics, model name, step names, exports and deployment paths
   * - A prepared split and estimator
     - ``project.run()``
     - Metrics and a finalized tracker
   * - Several candidates
     - ``compare_models(data, target)``
     - Scores, parameters, fold results and leaderboard

Supply a split and train-only preprocessing
-------------------------------------------

This example uses a stratified holdout. For repeated customers, replace
the split with group-based indices. For time series, reserve a later
period. In each case, supply training features, test features, training
labels, and test labels in that order.

The constructor below creates a new scaler and logistic regression on
each call. Fitting the pipeline learns the scaling parameters from the
training rows and reuses them on test and future observations.

.. code-block:: python

   from sklearn.datasets import load_iris
   from sklearn.linear_model import LogisticRegression
   from sklearn.model_selection import train_test_split
   from sklearn.pipeline import make_pipeline
   from sklearn.preprocessing import StandardScaler
   from bayaml import Project, register_model

   def scaled_classifier(max_iter=500):
       return make_pipeline(
           StandardScaler(), LogisticRegression(max_iter=max_iter)
       )

   register_model("scaled_classifier", scaled_classifier)
   df = load_iris(as_frame=True).frame
   X = df.drop(columns="target")
   y = df["target"]
   split = train_test_split(X, y, stratify=y, random_state=7, test_size=0.25)

   project = Project(df, target="target", workspace="runs")
   project.context.set_split_data(*split)
   project.model.create("scaled_classifier", max_iter=800)
   metrics = project.run()
   print(metrics["accuracy"])
   print(project.context.get_model().named_steps)

Registration is process-local. Use a unique name and a constructor accepting
keyword arguments. An estimator needs ``fit`` and ``predict``. Probability
metrics also require ``predict_proba`` and ``classes_``. For automatic candidate
selection, include ``classifier`` or ``regressor`` in the registration name.

Compare a registered pipeline
-----------------------------

Run the comparison on the training rows from the previous example.
Each fold fits a fresh pipeline. The grid keys match arguments on your
constructor. The built-in comparison uses shuffled folds, so use a
custom validation loop if the rows require groups or time ordering.

.. code-block:: python

   from bayaml import compare_models

   X_train, X_test, y_train, y_test = split
   train = X_train.assign(target=y_train)
   search = compare_models(
       train, target="target", folds=3, seed=7, workspace="runs",
       models=["scaled_classifier", "svm_classifier"],
       param_grids={"svm_classifier": {"C": [0.5, 1.0]}},
   )
   print(search["best_model"])

To use this for model selection, run the comparison before scoring
the final holdout. See :doc:`automl` for a complete evaluation sequence.

For mixed features, place a scikit-learn ``ColumnTransformer`` in the pipeline.
Use a numeric imputer for missing measurements and an encoder with
``handle_unknown="ignore"`` for categorical inputs. Follow the
`scikit-learn leakage guide <https://scikit-learn.org/stable/common_pitfalls.html>`_
when deciding which operations belong inside a fold.

Predict on new rows
-------------------

Continue with the fitted project above. Preserve column names and order
from the training features. Calling ``project.model.predict(rows)`` replaces
the prediction cache. Restore test predictions before evaluating again.
For a prediction that leaves the cache unchanged, call
``project.context.get_model().predict(rows)`` directly.

.. code-block:: python

   predictions = project.model.predict(X.iloc[:2])
   print(predictions)
   project.model.predict()
   print(project.evaluate.classification()["f1"])

Add a metric
------------

Cohen’s kappa measures agreement after accounting for chance. The callback
receives true labels and predicted labels and returns a single number.
Add the result after the usual evaluation and save the updated metrics.

.. code-block:: python

   from sklearn.metrics import cohen_kappa_score

   project.evaluate.custom_metric(cohen_kappa_score, name="kappa")
   project.tracker.log_metrics(project.context.get_metrics())
   print(project.tracker.finalize())

A tracker belongs to one project. Finalizing it again replaces that run's
JSON file. Create another project for a separate experiment.

Inspect an experiment
---------------------

* ``project.context.get_split_data()`` returns train features, test features,
  train labels, and test labels in that order.
* ``project.context.get_model()`` returns the estimator, including a registered
  scikit-learn pipeline if you trained one.
* ``project.guardian()`` reports heuristic warnings. For example, a majority
  class above 80% triggers an imbalance warning. Compare per-class errors
  and the costs of different decisions before changing the training data.
* To reproduce a run, keep the input snapshot and environment versions with
  the exact model parameters, seed and split strategy. A run ID alone cannot
  reconstruct training data.

Check stability across splits
-----------------------------

After training, ``project.stability(n_runs=5)`` clones a compatible fitted
estimator and refits it on repeated random splits. It keeps the holdout
size and estimator parameters, advancing the split seed each time.
The result includes the mean and standard deviation of accuracy or R².
The stability score is a bounded relative-variation heuristic. A model can
be consistently inaccurate, so read the actual scores as well. This check
uses random splits even if the original data was split chronologically.
