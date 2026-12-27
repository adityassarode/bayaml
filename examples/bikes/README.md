# Compare two instructions on bike rental data

[Explore the predictions](https://adityassarode.github.io/bayaml/bikes.html) or reproduce them locally. The two Python files change only the model family. Each trains on the same rows and evaluates the same 3,476 hours.

![Python instructions for a random forest and linear regression](../../media/bike-methods.png)

[Download the example files](https://github.com/adityassarode/bayaml/archive/refs/heads/main.zip), extract the ZIP, and open a terminal in the folder containing `examples/`.

```bash
pip install bayaml
mkdir -p runs/bikes
cd runs/bikes
python ../../examples/bikes/prepare.py
python ../../examples/bikes/forest.py
python ../../examples/bikes/linear.py
python ../../examples/bikes/generate.py
```

The short scripts print Bayaml's evaluation report. The last script fits both workflows and compares them to direct scikit-learn predictions. It writes a plan, the test rows and the means by month and hour for each model. The charts are custom views of those means. Read the sample count in each row of the means CSV before comparing groups.

## Random forest

![The forest shows morning and evening peaks in estimated bike rentals.](../../media/bikes-code.webp)

## Linear regression

![Linear regression on the same numeric features shows a gradual rise over the day.](../../media/bikes-linear.webp)

Hour enters the linear model as one numeric feature. With all other inputs fixed, the fitted line changes at the same rate through the day. A forest can learn different patterns at different hours. The linear model can also predict negative rentals. Try encoding hour as a category before repeating the experiment.

## Data and method

Source — [Hadi Fanaee-T, Bike Sharing, UCI Machine Learning Repository, 2013](https://doi.org/10.24432/C5W894), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The preparation script downloads the archive or reuses a local bikes.zip. It selects hourly records, drops the row identifier, raw date and two rider counts that add up to the target, and renames cnt to rentals.

Both runs use seed 42 and the default one-fifth test split. The highest random forest mean in the recorded run was 805.7575 rentals across four 6 PM test observations in August 2012. The recorded average was 832.5. The curves interpolate between 576 monthly groups by hour of day. This random split uses recorded weather from both 2011 and 2012. To evaluate a forecast, reserve a later test period and use only inputs available at prediction time.
