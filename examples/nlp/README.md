# Train two models from English instructions

Install the checkout with `python -m pip install -e .` from the repository root. Run these commands in a fresh working directory so the CSV files and tracking logs stay separate from your project. Replace the path with the location of your checkout.

```bash
examples=/path/to/bayaml/examples/nlp
python "$examples/prepare.py"
python "$examples/auto.py"
python "$examples/auto_bikes.py"
```

The first command downloads two public datasets, reuses any existing `raw.csv` and `bikes.zip` and writes `customers.csv` and `bikes.csv` in the current directory. The next two commands run the classifier and regressor. To inspect each model before training, run `churn.py` and `rentals.py` in place of the two Auto Mode scripts.

- [IBM Telco customer churn](https://github.com/IBM/telco-customer-churn-on-icp4d) contains 7,043 sample customers. We remove the identifier and mixed-type total charges, then rename Churn to churn. On our 20% test split the classifier caught 183 of 374 customers who left.
- [Bike Sharing](https://doi.org/10.24432/C5W894) by Hadi Fanaee-T, UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), contains 17,379 hours. We remove the index, date and the two rider counts that sum to the target, then rename cnt to rentals. The random 25% holdout measures error on sampled hours using recorded weather.

See the [walkthrough](../../docs/source/automode.rst) for evaluation caveats. The scores illustrate the workflow and can change with library versions.
