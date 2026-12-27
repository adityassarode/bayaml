Export a model for inference
============================

Use a FastAPI bundle to test a fitted estimator over HTTP, or export ONNX
for a compatible inference runtime. Save a known input and its expected
prediction so you can check the exported model.

Train and check one row
-----------------------

.. code-block:: python

   from sklearn.datasets import load_iris
   from bayaml import Project

   iris = load_iris(as_frame=True)
   project = Project(iris.frame, target="target", workspace="runs")
   project.train_and_evaluate("random_forest_classifier")
   example = iris.data.iloc[[0]]
   print(example.columns.tolist())
   print(example.to_numpy().tolist())
   print(project.context.get_model().predict(example).tolist())

The features are sepal length, sepal width, petal length, and petal width,
in centimeters. For ``[[5.1, 3.5, 1.4, 0.2]]`` the example predicts
``[0]``, the class code for setosa.

Create the FastAPI bundle
-------------------------

.. code-block:: python

   folder = project.deploy(mode="rest", output_dir="iris_service")
   print(sorted(path.name for path in folder.iterdir()))

Choose a new directory. Export replaces existing files with matching names.
The directory contains ``app.py``, ``model.pkl``, ``requirements.txt``,
and ``README.txt``. Starting the server is a separate step.

.. warning::

   Only run a bundle from a trusted source. Loading a pickle can execute
   code. The generated example has no authentication. Keep it on localhost
   while testing and restrict access before exposing it to other users.

Run the service locally
-----------------------

Use the same versions of Python, scikit-learn, and related libraries as
the training environment. The generated requirements list is unpinned.

.. code-block:: bash

   cd iris_service
   python -m pip install -r requirements.txt
   python -m uvicorn app:app --host 127.0.0.1 --port 8765

In a second terminal, test both endpoints.

.. code-block:: bash

   curl -fsS http://127.0.0.1:8765/health
   curl -fsS http://127.0.0.1:8765/predict \
     -H 'Content-Type: application/json' \
     -d '{"features":[[5.1,3.5,1.4,0.2]]}'

Expect ``{"status":"ok"}`` and ``{"predictions":[0]}``. The health check
only tests whether the service responds. The prediction request also
checks model loading, input shape, and the result for your known row.

Keep training and serving consistent
-------------------------------------

The endpoint accepts a two-dimensional array of numeric features in training
order. It calls the fitted estimator’s ``predict`` method. A transformation
inside a compatible fitted pipeline travels with that estimator. If you
encoded categories or scaled inputs separately, reproduce those operations
and the exact feature order before calling the endpoint.

A :doc:`threshold policy <thresholds>` holds its own estimator and decision
rule. Use ``policy.predict(features)`` to apply that rule. Exporting a
plain classifier alone would lose the chosen cutoff.

ONNX
----

Install the :doc:`onnx extra <installation>`. In the training session, run
``project.deploy(mode="onnx", output_dir="iris.onnx")``. The converter
uses a float tensor named ``input`` with one column per training feature.
Conversion depends on estimator support. Compare several predictions with
the original model before using the artifact.
