from bayaml import Project

homes = Project("homes.csv")
plan = homes.plan_workflow(
    "Estimate price with a random forest.",
    model_params={"n_estimators": 100},
)
for step in plan.steps:
    print(step.name)

homes.execute_workflow(plan)
