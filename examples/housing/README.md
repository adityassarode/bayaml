# Estimate a sale price from historical housing data

What would a model predict for a three-bedroom house built in 1925? Give Bayaml six facts about each home and ask it to estimate the sale price.

```python
from bayaml import Project

homes = Project("homes.csv")
homes.auto("Estimate price with a random forest.")
prices = homes.context.get_predictions()
print(f"${prices[0]:,.0f}")
```

## Reproduce the example

[Download the example files](https://github.com/adityassarode/bayaml/archive/refs/heads/main.zip), extract the ZIP, and open a terminal in `examples/housing/`.

```sh
pip install bayaml
python prepare.py
python homes.py
python direct.py
python check.py
python plan.py
```

- `prepare.py` downloads the [modeldata version of Ames Housing](https://modeldata.tidymodels.org/reference/ames.html) through [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/). To work offline, place a copy of the source file named `ames.csv` here. The script selects above-ground living area, above-ground bedroom count, full bathrooms above grade, year built, garage capacity and lot area, plus the sale price in dollars. It writes `homes.csv`.
- `homes.py` trains a model, prints the evaluation report and shows the first test prediction. The local parser matches supported words for a numeric estimate, the target column and the estimator.
- `direct.py` uses pandas and scikit-learn to make the same predictions. Both versions use seed 42 and set aside one fifth of the rows.
- `check.py` checks row order, sale prices and every unrounded estimate before exporting the test records to `holds.json`.
- `plan.py` sets the tree count explicitly and prints the planned steps before running them. To inspect the plan alone, omit the last line.

## Read the result

The first test row describes a 1,666 sq ft house on a 5,100 sq ft lot with three bedrooms, one full bath and one garage space. The model estimated **$138,414**. The recorded sale was **$161,000**. Matching the direct implementation shows that both scripts made the same predictions. A prediction can still differ from the sale price.

The 2,930 sales took place in Ames, Iowa from 2006 through 2010. A random split tests other sales from that period. These results cannot establish performance on future sales or in other cities. The illustration represents the use case. It stays fixed as you browse records.

See [Dean De Cock’s original paper](https://jse.amstat.org/v19n3/decock.pdf) for the data collection and variables. The recorded run used Python 3.12.14, pandas 3.1.2, NumPy 2.5.5 and scikit-learn 1.10.0. Exact estimates may vary with data and library versions.
