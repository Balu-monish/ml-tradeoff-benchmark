"""Default classifiers benchmarked by the CLI.

Chosen to span a range of cost profiles: a cheap linear baseline, a single
tree, two ensembles (bagging vs. boosting), a kernel method known to scale
poorly, and a lazy learner with near-zero train cost but expensive
inference.
"""

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

DEFAULT_ESTIMATORS = {
    "logistic_regression": LogisticRegression(max_iter=1000),
    "decision_tree": DecisionTreeClassifier(random_state=42),
    "random_forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "gradient_boosting": GradientBoostingClassifier(random_state=42),
    "svm_rbf": SVC(kernel="rbf"),
    "knn": KNeighborsClassifier(n_neighbors=5),
}
