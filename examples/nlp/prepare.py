"""Build the two sample tables from their original sources."""

from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import pandas as pd

if not Path("raw.csv").exists():
    urlretrieve(
        "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
        "master/data/Telco-Customer-Churn.csv",
        "raw.csv",
    )
df = pd.read_csv("raw.csv")
# Omit identifiers and the mixed-type total-bill column.
df = df.drop(columns=["customerID", "TotalCharges"])
df.rename(columns={"Churn": "churn"}).to_csv("customers.csv", index=False)

if not Path("bikes.zip").exists():
    urlretrieve(
        "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip",
        "bikes.zip",
    )
with ZipFile("bikes.zip") as z:
    bikes = pd.read_csv(z.open("hour.csv"))
# Remove the row index, date and the two components of the target.
bikes = bikes.drop(columns=["instant", "dteday", "casual", "registered"])
bikes.rename(columns={"cnt": "rentals"}).to_csv("bikes.csv", index=False)
