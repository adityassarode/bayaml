"""Direct scikit-learn equivalent, including an exact threshold search."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline


def fit_direct(train):
    X, y = train.drop(columns="failure"), train.failure
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(random_state=42, n_jobs=3),
    )
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    scores = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    misses = np.rint((1 - tpr) * y.sum())
    alarms = np.rint(fpr * (len(y) - y.sum()))
    threshold = thresholds[np.argmin(500 * misses + 10 * alarms)]
    return model.fit(X, y), threshold
