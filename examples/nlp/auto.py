from bayaml import Project

result = Project().auto(
    "Use customers.csv. "
    "Predict churn with a random forest. "
    "Hold out 20% for testing."
)
