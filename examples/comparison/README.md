# Compare Bayaml and scikit-learn on flight delays and power generation

Bayaml reads a short instruction and runs a scikit-learn workflow locally. These examples compare its predictions with direct calls to pandas and scikit-learn. Both paths start from the same prepared CSV. The data preparation and choice of features are explicit in [prepare.py](prepare.py).

| Task | Direct Python | Bayaml | Result on the same test rows |
| --- | --- | --- | --- |
| Classify late arrivals | [Classifier](flights_sklearn.py) | [Instruction](flights_bayaml.py) | 5,075 of 5,762 correct in both runs, or 88.08% |
| Estimate power output | [Regressor](power_sklearn.py) | [Instruction](power_bayaml.py) | 2.33 MW mean absolute error over 2,392 readings |

![Training and evaluating a classifier with and without Bayaml](../../media/comparison-python.png)

## Run both comparisons

[Download the example files](https://github.com/adityassarode/bayaml/archive/refs/heads/main.zip), extract the ZIP, and open a terminal in the folder containing `examples/`. The preparation step downloads the public data and refuses to replace existing input tables.

```bash
pip install "bayaml[excel]"
mkdir -p runs/comparison
cd runs/comparison
python ../../examples/comparison/inspect_plan.py
python ../../examples/comparison/prepare.py
python ../../examples/comparison/verify.py
```

[inspect_plan.py](inspect_plan.py) previews the target, model, test fraction and seed without training. [verify.py](verify.py) checks that both implementations used identical training and test data, model classes and settings, then compares every prediction. Run either training file directly to inspect it. The Bayaml scripts print the full evaluation report.

## What the numbers mean

**JFK departures.** The [US Bureau of Transportation Statistics data via nycflights13](https://nycflights13.tidyverse.org/reference/flights.html) includes 28,809 JFK departures with recorded delays in June through August 2013. The model uses month, day, scheduled departure hour and minute, departure delay and distance. An arrival at least 15 minutes late is a positive case. On our stratified 20% holdout, both scripts identified 1,295 late arrivals, missed 509 and produced 178 false alarms.

**Power generation.** We used the first worksheet of [Combined Cycle Power Plant](https://doi.org/10.24432/C5002N) by Pınar Tüfekci and Heysem Kaya, UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We renamed PE to megawatts. The target is the average electrical output at full load during the hour in which temperature, pressure, humidity and exhaust vacuum were measured. A random 25% holdout left 2,392 test readings.

![Estimating power output with and without Bayaml](../../media/comparison-regression.png)

The two paths use the same random forest and seed 42. Identical predictions establish agreement between implementations. The percentage measures this classifier on this split. The regression result uses an error in megawatts. Both are historical experiments. A forward-looking evaluation would require a time-based holdout and features available at prediction time.

Recorded with Python 3.12, pandas 3.1.2 and scikit-learn 1.10.0. Scores can change with the source data or library versions.
