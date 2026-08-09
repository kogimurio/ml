from sklearn import datasets
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import KFold, cross_val_score, StratifiedKFold, LeaveOneOut, LeavePOut, ShuffleSplit

X, y = datasets.load_iris(return_X_y=True)

clf = DecisionTreeClassifier(random_state=42)


# Cross Validations methods
k_folds = KFold(n_splits=5) # K-Fold
sk_folds = StratifiedKFold(n_splits=5) # Stratified K-Fold
loo = LeaveOneOut() # LOO CV
lpo = LeavePOut(p=2) # LPO CV
ss = ShuffleSplit(train_size=0.6, test_size=0.3, n_splits=5) # Shuffle Split CV

scores = cross_val_score(clf, X, y, cv=ss)

print("Cross Validation Scores:", scores)
print("Average CV Score:", scores.mean())
print("Number of CV Scores used in Average:", len(scores))

