from prepare import load_split

from bayaml import Project

train, test = load_split()
policy = Project(train).tune_threshold(
    "Classify failure with a random forest",
    miss_cost=500,
    false_alarm_cost=10,
    model_params={"n_jobs": 3},
)
print(policy.evaluate(test))
