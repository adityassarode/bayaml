"""Choose features known before sale for a historical housing example."""
from pathlib import Path

import pandas as pd


def prepare():
    source = Path("ames.csv")
    if not source.exists():
        source = ("https://raw.githubusercontent.com/vincentarelbundock/"
                  "Rdatasets/master/csv/modeldata/ames.csv")
    raw = pd.read_csv(source)
    columns = {"Gr_Liv_Area": "sqft", "Bedroom_AbvGr": "beds",
               "Full_Bath": "baths", "Year_Built": "built",
               "Garage_Cars": "garage", "Lot_Area": "lot",
               "Sale_Price": "price"}
    homes = raw[list(columns)].rename(columns=columns).dropna().astype(int)
    homes.to_csv("homes.csv", index=False)
    print(len(homes), "Ames sales")


if __name__ == "__main__":
    prepare()
