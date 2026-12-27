from bayaml import Project

result = Project().auto(
    "Use bikes.csv. "
    "Estimate rentals with a random forest. "
    "Reserve 25% for testing."
)
