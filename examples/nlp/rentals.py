from bayaml import Project

project = Project("bikes.csv")
plan = project.plan_workflow(
    "Estimate rentals with a random forest. "
    "Reserve 25% for testing."
)

print(plan.model_name)
result = project.execute_workflow(plan)
