"""Download the published Scania APS split, keeping its row order intact."""

from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/421/aps+failure+at+scania+trucks.zip"


def load_split():
    archive = Path("aps.zip")
    if not archive.exists():
        urlretrieve(URL, archive)
    with ZipFile(archive) as package:

        def read(part):
            with package.open(f"aps_failure_{part}_set.csv") as src:
                df = pd.read_csv(src, skiprows=20, na_values="na").copy()
            df["failure"] = df.pop("class").map({"pos": 1, "neg": 0})
            if df.failure.isna().any():
                raise ValueError("Unexpected class in APS dataset")
            return df

        return read("training"), read("test")
