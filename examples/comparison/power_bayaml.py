from bayaml import Project

project = Project()
run = project.auto(
    "Use plant.csv. Estimate megawatts "
    "with a random forest. Hold out 25%. "
    "Seed 42."
)
predictions = project.context.get_predictions()
