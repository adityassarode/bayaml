Control the training workflow
=============================

Use a Project when you need to inspect the fitted estimator, control the split,
or attach an evaluation to a run. Choose the entry point by the state you
already have.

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

Use scikit-learn splitters when you need grouped, chronological, or
custom sampling. Pass features and labels in the same row order.
The following example fits a scaler on the training rows only.
The pipeline applies that same scaler to test and future observations.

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

For mixed features, place a scikit-learn ``ColumnTransformer`` in the pipeline.
Use a numeric imputer for missing measurements and an encoder with
``handle_unknown="ignore"`` for categorical inputs. Follow the
`scikit-learn leakage guide <https://scikit-learn.org/stable/common_pitfalls.html>`_
when deciding which operations belong inside a fold.

Predict on new rows
-------------------

Continue with the fitted project above. Preserve column names and order
from the training features. External predictions replace the prediction
cache. Recompute test predictions before evaluating on the holdout.

.. code-block:: python

   predictions = project.model.predict(X.iloc[:2])
   print(predictions)
   project.model.predict()
   print(project.evaluate.classification()["f1"])

Add a metric
------------

The callback receives true labels and predicted labels. Return a single
number. Finalize the tracker again if you want to persist the added metric.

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
* ``project.guardian()`` reports heuristic warnings such as target imbalance.
  Investigate warnings using domain knowledge before changing a dataset.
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
