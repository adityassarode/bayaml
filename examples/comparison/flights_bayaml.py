from bayaml import Project

project = Project()
run = project.auto(
    "Use jfk.csv. Classify late with a "
    "random forest. Hold out 20%. Seed 42."
)
predictions = project.context.get_predictions()
