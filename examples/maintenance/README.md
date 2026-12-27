# When 99.24% accuracy costs more

The [Scania APS benchmark](https://doi.org/10.24432/C51S51) assigns 500 penalty units to a missed air pressure system fault and 10 to an unnecessary check. A random forest that classifies 99.24% of the test cases correctly still misses 106 of the 375 faults.

![Bayaml threshold example with Python and held-out results](../../media/threshold.png)

## Run the example

[Download the example files](https://github.com/adityassarode/bayaml/archive/refs/heads/main.zip), extract the ZIP, and open a terminal in the folder containing `examples/`.

    pip install bayaml
    mkdir -p runs/maintenance
    cd runs/maintenance
    python ../../examples/maintenance/with_bayaml.py

The script downloads the public dataset into aps.zip and reads the two official CSVs. Allow several minutes for five training folds and one final fit. To run both implementations and check the predictions, run the following from the same directory.

    python ../../examples/maintenance/verify.py

[Direct Python](direct.py) uses scikit-learn to generate validation probabilities and search distinct cutoffs. [Bayaml](with_bayaml.py) packages those steps into one call and returns a reusable policy. Both paths use median imputation fitted within each fold, 100 trees, stratified folds and seed 42. The verification script writes validation.csv. The first threshold represents the option of flagging nothing.

| Official test set | Default forest | Tuned cutoff |
| --- | ---: | ---: |
| Flag positive when vote share is | >50% | ≥4% |
| Faults found | 269 / 375 | 366 / 375 |
| Missed faults | 106 | 9 |
| False alarms | 15 | 534 |
| Test accuracy | 99.24% | 96.61% |
| Penalty units | 53,150 | 9,840 |

The 81.5% reduction compares the tuned cutoff with the default on one fitted forest. An independently tuned scikit-learn implementation gave the same decisions. Equal-cost mistakes or a limit on inspections could justify a different choice. [Explore the tradeoff](../../docs/source/thresholds.rst).

Source — Scania CV AB, APS Failure at Scania Trucks (2016), UCI Machine Learning Repository, [DOI 10.24432/C51S51](https://doi.org/10.24432/C51S51). The loader reads the archive directly from UCI, treats na as missing and maps the binary class to failure.
