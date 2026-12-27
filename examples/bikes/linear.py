from bayaml import Project

Project("bikes.csv").auto(
    "Estimate rentals with linear regression"
)
