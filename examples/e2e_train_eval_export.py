from sklearn.datasets import load_iris

from bayaml import Project


def main() -> None:
    flowers = load_iris(as_frame=True).frame
    flowers.to_csv("flowers.csv", index=False)
    project = Project(flowers, target="target", workspace="runs", seed=42)
    project.split.train_test(test_size=0.2)
    project.model.create("logistic_regression", max_iter=500)
    metrics = project.run()
    print(f"Accuracy: {metrics['accuracy']:.1%}")
    print(metrics["confusion_matrix"])
    project.export.pdf.to_pdf("iris.pdf")


if __name__ == "__main__":
    main()
