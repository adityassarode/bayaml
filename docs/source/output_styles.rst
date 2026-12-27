Read and format metrics
=======================

After fitting a classifier, call ``project.evaluate.classification(mode="table")``.
For a regressor, use ``project.evaluate.regression(mode="table")``.
The full dictionary remains available from ``project.context.get_metrics()``
regardless of display format.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Mode
     - Behavior
   * - ``dict``
     - Return the metrics without printing.
   * - ``original``, ``pretty``, ``full``, ``diagnostic``
     - Print a summary or detailed report and return the dictionary.
   * - ``table``, ``sklearn``, ``markdown``, ``latex``, ``json``
     - Print formatted output and return the dictionary.
   * - ``pandas``
     - Print and return a DataFrame with Metric and Value columns.
   * - ``numpy``
     - Print and return a one-dimensional array of scalar values.

In Auto Mode, put the format in the instruction, for example
``evaluate model markdown``. The ``mode`` keyword of ``Project.auto``
controls execution behavior.

Classification includes a nested confusion matrix. Probability-based metrics
require an estimator with ``predict_proba``. ROC AUC also needs every class
represented in the test set. For regression, R² is omitted when the test set
contains only one row. If you predicted on external inputs, call ``project.model.predict()``
again to restore test predictions before evaluation.

Which file should I export?
----------------------------

.. list-table::
   :header-rows: 1

   * - Method
     - Contents
   * - ``project.export.pdf.to_pdf("metrics.pdf")``
     - A human-readable snapshot of context metrics
   * - ``project.export.docx.to_docx("metrics.docx")``
     - An editable report of context metrics
   * - ``project.export.csv.to_csv("data.csv")``
     - Rows of the current DataFrame
   * - ``project.export.json.to_json("data.json")``
     - Records from the current DataFrame
   * - ``project.deploy(mode="onnx", output_dir="model.onnx")``
     - An inference artifact for a supported estimator

Precision, recall, and F1 use class frequencies as weights. Balanced
accuracy gives each observed class equal weight. The confusion matrix uses
true labels as rows and predicted labels as columns. For numeric regression,
MAE and RMSE have the units of the target. RMSE penalizes larger mistakes
more heavily. Compare metrics across models on identical validation splits.
