Iris classification, from plan to errors
========================================

The Iris example compares three estimators, selects one using validation
scores, then examines its mistakes on 30 flowers set aside before the search.
Open the `interactive report <bayaml-report.html>`_ to switch between views.

Reproduce the report
--------------------

From the repository root, install the checkout and run the example.

.. code-block:: bash

   python -m pip install -e .
   python examples/portfolio.py

Open ``bayaml-report.html`` in your browser. The charts and logo are embedded.
No web server or external dataset is required. The script replaces a file of
the same name. The example writes its tracker records to a temporary directory.

1. Reserve the test rows
------------------------

A stratified split with seed 42 allocates 120 flowers to training and 30 to
testing. Each species contributes 40 training and 10 test rows. All four
features are numeric measurements. The target is the species code.

2. Compare five validation folds
--------------------------------

.. image:: ../../media/comparison.png
   :alt: Five fold scores and mean accuracy for three classifiers
   :width: 100%

Each estimator trains on 96 rows and predicts 24 rows per fold. For this
run the SVM averaged 96.7%, logistic regression 95.8%, and random forest
95.0%. Just one additional correct prediction across 120 validation rows
changes mean accuracy by about 0.83 percentage points. The ranking is close.

3. Fit the selected model
-------------------------

.. image:: ../../media/workflow.png
   :alt: Instruction, parameters and ordered training steps
   :width: 100%

The script generates an instruction from the winning model and verifies
that the workflow reproduces the original holdout indices. The plan ID
identifies the ordered operations and in-memory input used in this run.

4. Interpret the error
----------------------

.. image:: ../../media/evaluation.png
   :alt: The confusion matrix places one versicolor in the virginica column.
   :width: 100%

The SVM predicted one versicolor as virginica. The other 29 predictions
were correct. The observed test accuracy and mean validation accuracy
both round to 96.7% here, but they measure different predictions.
A different split, dataset, or scikit-learn version may change the result.

Inspect the implementation
--------------------------

.. literalinclude:: ../../examples/portfolio.py
   :language: python
   :pyobject: experiment

Capture slides for a presentation
---------------------------------

The optional screenshot utility uses Playwright and Chromium. Run it only on
the trusted HTML produced by the example. It renders a local document with
JavaScript enabled.

.. code-block:: bash

   python -m pip install playwright
   python -m playwright install chromium
   python examples/capture_report.py

If Chromium is already installed, pass its executable path with
``--chromium`` instead of installing another copy. The output directory
``portfolio/`` contains three PNG files and a PDF. Include the dataset,
split, and evaluation protocol when sharing the result.
