from bayaml import Project

customers = Project("customers.csv")
customers.auto(
    "Classify churn with a random forest. "
    "Hold out 20% for testing."
)
labels = customers.context.get_y_test()
predicted = customers.context.get_predictions()
print("Test customers", len(labels))
print("Flagged", (predicted == "Yes").sum())
print("Left", (labels == "Yes").sum())
print("Caught", ((labels == "Yes") & (predicted == "Yes")).sum())
