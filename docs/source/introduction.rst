Prepare your data
=================

Each row should represent one observation. Choose one target column and remove
identifiers or fields that reveal the outcome. A model trained to predict a
delivery delay, for example, should never see the actual arrival time.

**Classification** predicts a label. Integer, unsigned integer, boolean and
object targets default to classification. **Regression** predicts a quantity.
Use floating-point targets for measurements, or set the task explicitly in
a :doc:`workflow file <cli>` when predicting integer quantities.

Use a pandas DataFrame or a local CSV, JSON or Excel file. Project also
accepts direct HTTP(S) CSV URLs, which require network access. Check the
input before training.

.. code-block:: python

   import pandas as pd

   df = pd.read_csv("flowers.csv")
   print(df.dtypes)
   print(df.isna().sum())
   print(df["target"].value_counts())

.. image:: ../../media/intro.png
   :alt: Ames Housing example with floor area, bedrooms and year built shown next to a sale price estimate.
   :width: 100%

The :doc:`housing example <gallery>` uses six inputs available before the
sale. `Inspect all six inputs <housing.html#inspect>`_ and compare the
model estimate with the sale price.

For manual training and AutoML, supply numeric features without missing
values. Fit learned transformations on training data only. Keep repeated
observations of the same subject together and use chronological splits for
time series. The built-in random split assumes independent rows.
