from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

from bayaml import compare_models

data = load_diabetes(as_frame=True).frame
train, test = train_test_split(data, random_state=42, test_size=0.2)
result = compare_models(
    train, target="target", task="regression", folds=3,
    models=["linear_regression", "random_forest_regressor"],
    param_grids={"random_forest_regressor": {"max_depth": [3, 6]}},
)
for row in result["leaderboard"]:
    print(row["model"], round(row["score"], 3))
