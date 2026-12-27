"""Prepare identical inputs for the two implementations in an empty directory."""

from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

FLIGHTS = (
    "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
    "master/csv/nycflights13/flights.csv"
)
PLANT = "https://archive.ics.uci.edu/static/public/294/combined+cycle+power+plant.zip"


def prepare():
    for filename in ["jfk.csv", "plant.csv"]:
        if Path(filename).exists():
            raise FileExistsError(
                f"Use a fresh directory to avoid overwriting {filename}"
            )
    flights = pd.read_csv(FLIGHTS)
    summer = (
        flights.loc[(flights.origin == "JFK") & flights.month.between(6, 8)]
        .dropna(subset=["arr_delay", "dep_delay"])
        .reset_index(drop=True)
    )
    # Use only information available when the plane leaves the gate.
    x = summer[["month", "day", "hour", "minute", "dep_delay", "distance"]].copy()
    x["late"] = (summer.arr_delay >= 15).astype(int)
    with urlopen(PLANT, timeout=60) as response:
        data = response.read()
    with ZipFile(BytesIO(data)) as archive:
        plant = pd.read_excel(archive.open("CCPP/Folds5x2_pp.xlsx"), sheet_name=0)
    plant.rename(columns={"PE": "megawatts"}, inplace=True)
    assert "megawatts" in plant
    x.to_csv("jfk.csv", index=False)
    plant.to_csv("plant.csv", index=False)
    return summer


if __name__ == "__main__":
    prepare()
