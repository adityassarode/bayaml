Real datasets and code comparisons
===================================

Choose a question, inspect a recorded run, and use the code tabs to
reproduce it. Each example links to its preparation script. To get
started without a download, try the :ref:`flight preview <flight-plan>`
or the :doc:`digits quickstart <quickstart>`.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Dataset
     - Question to investigate
   * - `Bike rentals`_
     - Can a linear model capture both rush-hour peaks?
   * - `Sale prices`_
     - Do two implementations return the same price for every home?
   * - `Late flights`_
     - How many late arrivals do both classifiers miss?
   * - `Power generation`_
     - What does an error of 2.33 MW mean?
   * - `Customer churn`_
     - How many customers left without being flagged?
   * - :doc:`Truck faults <thresholds>`
     - Is catching another fault worth more false alarms?

For each comparison, keep the feature set, training rows, and estimator
settings fixed. Agreement between implementations checks the workflow.
To judge prediction quality, compare the outputs with observed values.

Bike rentals
------------

Both models use the same calendar and weather features. Only the model
family changes in the instruction. Select a tab to see how each model
represents the morning and evening peaks.

.. image:: ../../media/bike-methods.png
   :alt: Two calls to Project.auto estimate rentals using either a random forest or linear regression.
   :width: 100%

.. tab-set::

   .. tab-item:: Random forest

      .. literalinclude:: ../../examples/bikes/forest.py
         :language: python

      .. image:: ../../media/bikes-code.webp
         :alt: The forest predicts morning and evening peaks. Its largest group mean is 806 rentals.
         :width: 100%

   .. tab-item:: Linear regression

      .. literalinclude:: ../../examples/bikes/linear.py
         :language: python

      .. image:: ../../media/bikes-linear.webp
         :alt: With a single numeric hour feature the linear model shows a gradual increase over the day.
         :width: 100%

The chart groups predictions by month and hour. The forest's highest
mean covers four test observations at 6 PM in August 2012. The linear model
treats hour as one numeric feature. With all other features fixed, it can fit
only one slope over the day. Try encoding hour as a category and repeating
the experiment.

`Compare both charts <bikes.html>`_ or
`reproduce the runs <https://github.com/adityassarode/bayaml/tree/main/examples/bikes>`_.
The source is `Hadi Fanaee-T's Bike Sharing dataset <https://doi.org/10.24432/C5W894>`_
under `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`_. We removed
the row ID, raw date and rider counts that reveal the target, then renamed
the total to rentals. The random split uses observed weather. Evaluating a
forecast would require a later test period and inputs known in advance.

Sale prices
-----------

The two scripts estimate sale prices from six features of each home in
Ames, Iowa. The Bayaml example accesses the predictions through the
project context. The direct implementation calls the fitted forest.

.. image:: ../../media/homes-compare.png
   :alt: Bayaml and scikit-learn give the same first estimate of $138,414 and match on all 586 test rows.
   :width: 100%

.. tab-set::

   .. tab-item:: Bayaml

      .. literalinclude:: ../../examples/housing/homes.py
         :language: python

   .. tab-item:: pandas and scikit-learn

      .. literalinclude:: ../../examples/housing/direct.py
         :language: python

The first home sold for $161,000, so both models underestimated the sale
price. Agreement checks the implementation. Compare each estimate with
the recorded price to judge its error.

`Browse the test homes <housing.html>`_ or
`run the comparison <https://github.com/adityassarode/bayaml/tree/main/examples/housing>`_.
The sales took place from 2006 through 2010.

.. _flight-plan:

Late flights
------------

The classification target is whether a flight arrives at least 15 minutes
late. At departure, we know the scheduled time, departure delay and distance.
The arrival delay must stay out of the features.

.. image:: ../../media/plan-code.png
   :alt: Inspect the target late, classifier, test fraction and seed before reading the CSV.
   :width: 100%

.. literalinclude:: ../../examples/comparison/inspect_plan.py
   :language: python

The preview works without a local file. To train, follow the
`flight and power data instructions <https://github.com/adityassarode/bayaml/tree/main/examples/comparison>`_.
The same folder contains a verifier that checks the split, estimator settings
and every test prediction for both examples.

.. image:: ../../media/flight-code.png
   :alt: Matching predictions on 5,762 JFK departures, including 1,295 late arrivals detected and 509 missed.
   :width: 100%

.. tab-set::

   .. tab-item:: Bayaml

      .. literalinclude:: ../../examples/comparison/flights_bayaml.py
         :language: python

   .. tab-item:: pandas and scikit-learn

      .. literalinclude:: ../../examples/comparison/flights_sklearn.py
         :language: python

On 5,762 test flights the two classifiers identified 1,295 late
arrivals and missed 509. They also flagged 178 flights that arrived
within the allowed window. These counts show how much work the alerts
would create for an operations team.

.. _power-output:

Power generation
----------------

How many megawatts did the power plant produce? The features record
temperature, pressure, humidity and exhaust vacuum during the same hour.
The instruction specifies a numeric target and reserves a quarter of the
readings for testing.

.. image:: ../../media/power-code.png
   :alt: Two implementations of a random forest regressor return matching estimates for 2,392 readings.
   :width: 100%

.. tab-set::

   .. tab-item:: Bayaml

      .. literalinclude:: ../../examples/comparison/power_bayaml.py
         :language: python

   .. tab-item:: pandas and scikit-learn

      .. literalinclude:: ../../examples/comparison/power_sklearn.py
         :language: python

The mean absolute difference between estimated and recorded output
was 2.33 MW across the 2,392 test readings. This averages the size of
each error, regardless of whether the estimate was high or low.

`Prepare the data and verify both scripts <https://github.com/adityassarode/bayaml/tree/main/examples/comparison>`_.
The source is `Combined Cycle Power Plant <https://doi.org/10.24432/C5002N>`_
by Pınar Tüfekci and Heysem Kaya, UCI, CC BY 4.0. The example uses the
first worksheet and renames PE to megawatts.

Customer churn
--------------

Imagine a retention team calling every customer the model flags. On
the IBM Telco test split, that means 303 calls. Of those customers,
183 left. Another 191 left without being flagged. Inspect the two
groups separately before deciding whether to use the classifier.

.. image:: ../../media/churn-code.png
   :alt: Python compares predicted labels with observed churn and prints the counts.
   :width: 100%

.. literalinclude:: ../../examples/gallery/churn.py
   :language: python

`Prepare the customer data <https://github.com/adityassarode/bayaml/tree/main/examples/nlp>`_
before running this example. To change how a classifier weighs missed cases
and false alarms, see :doc:`thresholds`.

More examples
-------------

* :doc:`Compare regressors by validation score <automl>`
* :doc:`Run a YAML configuration from the command line <cli>`
* :doc:`Explore a confusion matrix <case_study>`
