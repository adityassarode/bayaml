Interpret metrics and export results
=====================================

For a classifier, you might need to know how many cancellations it
missed. For a price estimate, you might care about the typical error
in dollars. Both tasks use the test predictions cached by a fitted project.

Read a confusion matrix
-----------------------

.. code-block:: python

   import pandas as pd
   from sklearn.datasets import load_iris
   from bayaml import Project

   iris = load_iris(as_frame=True)
   project = Project(iris.frame, target="target", workspace="runs")
   scores = project.train_and_evaluate("svm_classifier")
   matrix = pd.DataFrame(scores["confusion_matrix"],
                         index=iris.target_names, columns=iris.target_names)
   print(matrix)

Rows are true classes and columns are predictions. A count in the
``versicolor`` row and ``virginica`` column means the model called a
versicolor a virginica. Here every class is represented. In general,
use the sorted union of observed and predicted labels for the axes.

* **Recall for one class** is the diagonal count divided by that row’s
  total. **Precision** divides the same count by its column’s total.
* Bayaml’s reported **precision**, **recall**, and **F1** weight each
  class by its frequency. **Balanced accuracy** gives each class present
  in the test labels equal weight when averaging recall.
* **Log loss** and **ROC AUC** need class probabilities and known labels.
  ROC AUC also needs all trained classes represented in the test set.

For an example where the two types of error have different consequences,
see :doc:`thresholds`.

Read a regression report
------------------------

The :ref:`power plant example <power-output>` has a mean absolute error
of 2.33 megawatts on the recorded split. **MAE** averages absolute
differences in the target’s units. **RMSE** gives larger mistakes more
weight. The residual is the observed value minus the prediction, so a
positive mean residual suggests the model tends to underestimate.

**R²** measures performance relative to predicting the mean target value.
It can be negative. Bayaml omits it for a one-row test set.

Choose an output format
-----------------------

Continue with the fitted project above. Replace ``classification`` with
``regression`` for a regressor.

.. code-block:: python

   report = project.evaluate.classification(mode="table")
   scores = project.context.get_metrics()

.. list-table::
   :header-rows: 1

   * - Mode
     - Behavior
   * - ``dict``
     - Return the dictionary without printing.
   * - ``original``, ``pretty``, ``full``, ``diagnostic``
     - Print a summary or report and return the dictionary.
   * - ``table``, ``sklearn``, ``markdown``, ``latex``, ``json``
     - Print the formatted output and return the dictionary.
   * - ``pandas``
     - Print and return a DataFrame with Metric and Value columns.
   * - ``numpy``
     - Print and return a one-dimensional array of scalar values.

The context retains the full metrics dictionary in each mode. In Auto
Mode, use ``evaluate as json`` to print JSON to the terminal. To persist
metrics as JSON, write the dictionary explicitly.

.. code-block:: python

   import json
   from pathlib import Path

   Path("metrics.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
   project.export.pdf.to_pdf("metrics.pdf")

Which file should I export?
----------------------------

.. list-table::
   :header-rows: 1

   * - Method
     - Contents
   * - ``project.export.pdf.to_pdf("metrics.pdf")``
     - Snapshot of the current metrics
   * - ``project.export.docx.to_docx("metrics.docx")``
     - Editable metrics report
   * - ``project.export.csv.to_csv("data.csv")``
     - Current DataFrame
   * - ``project.export.json.to_json("data.json")``
     - Records from the current DataFrame
   * - ``project.export.excel.to_excel("data.xlsx")``
     - Current DataFrame as an Excel workbook
   * - ``project.deploy(mode="onnx", output_dir="model.onnx")``
     - Inference artifact for a supported estimator

Explicit relative output paths resolve from the working directory.
Check the selected columns before sharing a table export. It can include
the target, identifiers, or personal information.
