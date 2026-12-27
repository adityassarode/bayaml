from bayaml import Project

project = Project("customers.csv")
plan = project.plan_workflow(
    "Predict churn with a random forest. "
    "Hold out 20% for testing."
)

print(plan.model_name)
result = project.execute_workflow(plan)
