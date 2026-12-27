from bayaml import Project

Project("bikes.csv").auto(
    "Estimate rentals with a random forest"
)
