Inspect a classifier’s mistakes
===============================

Which handwritten digits does a random forest confuse? In this example
you will fit a classifier, find the rows it misread, and recover the
original pixel values behind each prediction.

Install Bayaml in your terminal.

.. code-block:: bash

   pip install bayaml

Start Python in a writable directory. The
`digits dataset <https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html>`_
ships with scikit-learn. Each of its 1,797 rows contains 64 pixel values
from an 8 × 8 image and a label from 0 to 9.

Train and inspect the test rows
-------------------------------

.. literalinclude:: ../../examples/gallery/digits.py
   :language: python

``Project`` copies the DataFrame and treats ``digit`` as the label to
predict. With the default 20% holdout, 1,437 rows go into training and
360 into testing. Bayaml keeps the class proportions close to those of
the original data by stratifying this split.

``get_split_data()`` returns training features, test features, training
labels, and test labels in that order. The predictions follow test-row
order. Attaching them to ``actual`` before sorting or filtering preserves
the original index.

Read the result
---------------

This run produced the following rows. Your results can vary with
scikit-learn versions.

.. code-block:: text

         digit  predicted
   1553      8          1
   1666      8          7
   129       8          1
   1790      8          1
   1210      8          7

.. image:: ../../media/digits.png
   :alt: The five misclassified eights plotted from the 64 pixel features of each test row.
   :width: 100%

The forest recognized 30 of the 35 eights. It read the others as 1 or 7.
To see these counts across every digit, continue in the same session.

.. code-block:: python

   print(metrics["confusion_matrix"][8])
   print(errors.value_counts().head())
   print(project.context.get_model().get_params()["n_estimators"])

Here the true and predicted labels cover 0 through 9, so row 8 of the
matrix corresponds to the digit 8. The diagonal counts correct predictions.
The two off-diagonal counts in columns 1 and 7 explain the five rows above.

Inspect a single prediction
---------------------------

Use the original index to retrieve the input. Double brackets keep the
two-dimensional shape expected by scikit-learn.

.. code-block:: python

   index = errors.index[0] if len(errors) else X_test.index[0]
   row = X_test.loc[[index]]
   forest = project.context.get_model()
   print(row.to_numpy().reshape(8, 8))
   print("Label", actual.loc[index], "Prediction", forest.predict(row)[0])

Calling the estimator directly leaves Bayaml’s cached test predictions intact.
The `plotting script <https://github.com/adityassarode/bayaml/blob/main/examples/gallery/plot_digits.py>`_
uses the same row lookup for the figure above.

Find the saved results
----------------------

.. code-block:: python

   import json
   from pathlib import Path

   record = Path("runs/tracking") / project.tracker.run_id / "run.json"
   saved = json.loads(record.read_text(encoding="utf-8"))
   print(saved["params"])
   print(saved["metrics"]["confusion_matrix"][8])

This file holds parameters and metrics. The fitted forest and test rows
remain in the Python session. See :doc:`architecture` for what to save
when you need to reproduce a run later.

Next, :doc:`prepare your own table <introduction>`,
:doc:`compare models <automl>`, or try the
:doc:`same workflow through the CLI <cli>`.
