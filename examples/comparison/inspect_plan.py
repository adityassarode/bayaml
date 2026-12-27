from bayaml import Project

plan = Project().plan_workflow(
    "Use jfk.csv. Classify late with a "
    "random forest. Hold out 20%. Seed 42."
)
print(plan.model_name)
for step in plan.steps:
    if step.name in ("set_target", "split"):
        print(step.params)
