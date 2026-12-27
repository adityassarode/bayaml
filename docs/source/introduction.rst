Prepare a table for training
============================

Start with the moment when the prediction will be made. For a flight
departing JFK, the departure delay is already known. The actual arrival
time would reveal the answer. Remove it before asking a model to predict
whether the flight will arrive late.

Choose an input
---------------

``Project`` accepts a pandas DataFrame, a path to a CSV, JSON, XLS or
XLSX file, or a direct HTTP(S) URL ending in ``.csv``. A DataFrame lets
you use pandas first to select columns, parse dates, or load data from
another system. Excel requires the :doc:`excel extra <installation>`.

.. code-block:: python

   from sklearn.datasets import load_diabetes
   from bayaml import Project

   data = load_diabetes(as_frame=True).frame
   print(data.dtypes)
   print(data.isna().sum())
   print(data["target"].describe())

   project = Project(data, target="target", workspace="runs")
   scores = project.train_and_evaluate("linear_regression", task="regression")
   print("Mean absolute error", round(scores["mae"], 2))

For your own data, replace ``data`` with your table and use the exact,
case-sensitive name of the column you want to predict. Each row should
describe one observation. Remove rows without a known target before training.

Choose the task by the meaning of the target
--------------------------------------------

.. list-table::
   :header-rows: 1

   * - Question
     - Target
     - Task
   * - Will a flight arrive late?
     - A yes/no label
     - ``classification``
   * - Which digit did someone write?
     - One of ten categories
     - ``classification``
   * - How many bikes were rented?
     - An integer count
     - ``regression``
   * - What did a house sell for?
     - A price in dollars
     - ``regression``

Bayaml infers classification for integer, unsigned integer, boolean, and
object targets. Other dtypes default to regression. For counts or numeric
category codes, set ``task`` explicitly. In :doc:`English instructions <automode>`,
use ``classify`` for categories and ``estimate`` for quantities.

Keep the test set independent
-----------------------------

* **Features.** Remove IDs and columns calculated from the answer. Bike
  rentals are the sum of casual and registered rides. Leaving either count
  in a demand model gives it information unavailable in advance.
* **Rows.** The default split shuffles observations. If records share a
  customer or belong to a time series, use a grouped or chronological
  split that matches the intended prediction.
* **Preprocessing.** For the built-in estimators, start with complete numeric
  features. Fit imputers, encoders, and scalers on training rows, including
  inside each validation fold. The :doc:`developer guide <developer>` shows how to
  register a pipeline and supply your own split.

Auto Mode applies its cleaning and one-hot encoding to the full input
before splitting. For experiments with learned preprocessing, use a
pipeline instead. The :doc:`threshold tuning <thresholds>` workflow fits its built-in
median imputer inside each training fold.

.. image:: ../../media/intro.png
   :alt: Inspect a historical Ames sale using the six features supplied to a random forest.
   :target: housing.html

`Inspect the six inputs for each home <housing.html#inspect>`_ in the Ames
example. Decide which information would have been available before the sale.
