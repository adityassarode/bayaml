Follow one model from selection to test
========================================

Three classifiers give similar validation scores on the Iris dataset.
How much evidence separates them? In this walkthrough you can see which
rows each estimator used, how the winner was chosen, and exactly which
species it confused on the test set.

Open the `interactive report <bayaml-report.html>`_ to switch between
the training plan, the comparison, and the confusion matrix.

Reproduce the report
--------------------

Install Bayaml from PyPI. The report uses a Python script, an HTML
template, and the Bayaml logo. `Download the example files
<https://github.com/adityassarode/bayaml/archive/refs/heads/main.zip>`_,
extract the ZIP, and open a terminal in the folder containing ``examples/``.

.. code-block:: bash

   pip install bayaml
   python examples/portfolio.py

Open ``bayaml-report.html`` in your browser. The charts and logo are embedded.
No web server or external dataset is required. The script replaces a file of
the same name. The example writes its tracker records to a temporary directory.

1. Reserve the test rows
------------------------

Reserve 30 flowers before comparing candidates. A stratified split with
seed 42 leaves 120 for training. Each species contributes 40 training and 10 test rows. All four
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

The script translates the winning estimator into an instruction and passes
the selected parameters to ``plan_workflow``. After execution, it checks
that the model name matches the winner and the test indices match the
original holdout. These checks guard against accidentally scoring a
different model or reusing validation rows as test data.

4. Interpret the error
----------------------

.. image:: ../../media/evaluation.png
   :alt: The confusion matrix places one versicolor in the virginica column.
   :width: 100%

The SVM predicted one versicolor as virginica. The other 29 predictions
were correct. The mean validation score and the test score happen to
round to the same value. They summarize different rows. With only ten
test examples of each species, one additional mistake would change
recall for that species by ten percentage points.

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
