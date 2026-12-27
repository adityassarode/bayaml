Train and inspect a classifier
==============================

After :doc:`installation`, run this example in a writable directory. Iris
contains 150 flowers, four measurements per flower, and three species.
The target is the species number.

.. literalinclude:: ../../examples/e2e_train_eval_export.py
   :language: python

Run ``python examples/e2e_train_eval_export.py`` from the checkout to generate
the same files. The split holds out 30 rows. The model learns from the other
120 rows. Accuracy is the fraction of held-out flowers classified correctly.

Reading the results
-------------------

* ``iris.pdf`` contains the evaluation report.
* ``flowers.csv`` contains the input for the :doc:`cli` walkthrough.
* ``runs/tracking/<run_id>/run.json`` stores the metrics and run identifier.

In the confusion matrix, entry ``[i][j]`` counts flowers of species ``i``
predicted as species ``j``. The sum of all cells should be 30. Look at
off-diagonal counts to see which species the model confuses.

To see how the same split works with a language instruction, try this
second example. It renames the target, previews the plan and trains an SVM.
Use a separate directory to keep both PDF reports.

.. literalinclude:: ../../examples/gallery/flowers.py
   :language: python

For another split or a different dataset, create a new ``Project``.
To change how metrics appear, see :doc:`output_styles`.
