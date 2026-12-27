# Reproduce the code examples

[View the gallery](https://adityassarode.github.io/bayaml/gallery.html). [Download the example files](https://github.com/adityassarode/bayaml/archive/refs/heads/main.zip), extract the ZIP, and open a terminal in the folder containing `examples/`. Use a fresh directory for generated reports and tracker files.

```bash
pip install bayaml
mkdir -p runs/gallery
cd runs/gallery
python ../../examples/gallery/flowers.py
python ../../examples/gallery/search.py
python ../../examples/comparison/inspect_plan.py
```

The examples use Iris and diabetes data bundled with scikit-learn. The last command previews the plan without reading the flight data.

![The Python call and the model, target and split it produces](../../media/plan-code.png)

## Inspect handwritten digits

From the same `runs/gallery` directory, run the quickstart or recreate its chart.

```bash
python ../../examples/gallery/digits.py
python ../../examples/gallery/plot_digits.py
```

The second command runs the example again and writes `digits.png`. It plots up to five test rows labeled 8 that the forest misclassified, in test order. Pixel intensity runs from 0 to 16. The numbers below each tile are indices into [scikit-learn’s digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). Results can vary across library versions.

![Five handwritten eights read as ones and sevens](../../media/digits.png)

## Run a YAML file

Generate `flowers.csv` with the Iris example, then run the configuration in the same working directory.

```bash
python ../../examples/e2e_train_eval_export.py
bayaml run ../../examples/gallery/train.yaml
```

![The YAML configuration and a recorded run identifier](../../media/yaml-code.png)

## Inspect churn predictions

The [preparation script](../nlp/prepare.py) downloads the IBM Telco sample and UCI Bike Sharing datasets. The churn script prints the confusion counts after the standard report.

```bash
python ../../examples/nlp/prepare.py
python ../../examples/gallery/churn.py
```

![The forest flagged 303 customers and 183 of them left](../../media/churn-code.png)

For the side-by-side examples, follow the separate data instructions for [bike rentals](../bikes), [Ames homes](../housing), [flights and power](../comparison) and [truck maintenance](../maintenance).
