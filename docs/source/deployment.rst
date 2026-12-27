Export a fitted model
=====================

Start with a trained project. This example creates a FastAPI application
in a new directory. Choose an unused path because export replaces files
with matching names.

.. code-block:: python

   from sklearn.datasets import load_iris
   from bayaml import Project

   project = Project(load_iris(as_frame=True).frame, target="target")
   project.split.train_test()
   project.model.create("random_forest_classifier")
   project.run()
   project.deploy(mode="rest", output_dir="iris_service")

Run the service locally
-----------------------

Use the same Python and scikit-learn versions as the training environment.
Only load trusted bundles. Unpickling a model can execute code.

.. code-block:: bash

   cd iris_service
   python -m pip install -r requirements.txt
   python -m uvicorn app:app --host 127.0.0.1 --port 8000

In a second terminal, check the service and submit one row of measurements
in training order. For Iris these are sepal length, sepal width, petal length
and petal width in centimeters.

.. code-block:: bash

   curl -fsS http://127.0.0.1:8000/health
   curl -fsS http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"features":[[5.1,3.5,1.4,0.2]]}'

The health response reports ``ok``. The prediction response contains
``{"predictions":[0]}``. Supply numeric rows in the same order and encoding
used during training. The bundle contains the fitted estimator. Apply any
separate preprocessing before sending requests. Keep this example local
until you configure authentication and access controls.

ONNX
----

Install ``skl2onnx`` and ``onnx``, then call
``project.deploy(mode="onnx", output_dir="iris.onnx")`` in the training
session. Conversion depends on estimator support. Compare predictions
against the original model before using the artifact.
