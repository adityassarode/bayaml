"""Recreate bikes.csv from UCI Bike Sharing, see README.md for attribution."""
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import pandas as pd

if not Path("bikes.zip").exists():
    urlretrieve(
        "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip",
        "bikes.zip",
    )
with ZipFile("bikes.zip") as z:
    bikes = pd.read_csv(z.open("hour.csv"))
# The rider counts add up to the target. Remove them, the row ID and raw date.
bikes = bikes.drop(columns=["instant", "dteday", "casual", "registered"])
bikes.rename(columns={"cnt": "rentals"}).to_csv("bikes.csv", index=False)
