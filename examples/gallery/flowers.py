from sklearn.datasets import load_iris
from bayaml import Project

flowers = load_iris(as_frame=True).frame.rename(columns={"target": "species"})
project = Project(flowers, workspace="runs")
plan = project.plan_workflow(
    "Classify species with an SVM, hold out 20%, seed 42, evaluate as dict"
)
for step in plan.steps:
    print(step.name, step.params)

result = project.execute_workflow(plan)
print(result["metrics"]["confusion_matrix"])
project.export.pdf.to_pdf("iris.pdf")
