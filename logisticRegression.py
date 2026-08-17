import numpy as np
from sklearn import linear_model
import pickle
import sklearn
import joblib

#Reshaped for Logistic function.
#X represents the size of a tumor in centimeters.
X = np.array([3.78, 2.44, 2.09, 0.14, 1.72, 1.65, 4.92, 4.37, 4.96, 4.52, 3.69, 5.88]).reshape(-1,1)

#Note: X has to be reshaped into a column from a row for the LogisticRegression() function to work.
#y represents whether or not the tumor is cancerous (0 for "No", 1 for "Yes").
y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])

"""best = 0
for _ in range(30):
    x_train, x_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y, test_size = 0.1)

    logr = linear_model.LogisticRegression()
    logr.fit(x_train, y_train)

    acc = logr.score(x_test, y_test)
    print(f"Accuracy {acc}")
    
    if acc > best:
        best = acc
        # Save the model with Pickle
        # with open("logistic_model.pkl", 'wb') as f:
        #     pickle.dump(logr, f)
        # Save the model with Joblib
        joblib.dump(logr, "model.pkl")"""
        
    
# Load the model
# with open("logistic_model.pkl", "rb") as f:
#     logr = pickle.load(f)
logr = joblib.load("model.pkl")

log_odds = logr.coef_
odds = np.exp(log_odds)

def logit2prob(logr, x):
    log_odds = logr.coef_ * x + logr.intercept_
    odds = np.exp(log_odds)
    probability = odds / (1 + odds)
    return probability
#predict if tumor is cancerous where the size is 3.46cm:
predicted = logr.predict(np.array([2.46]).reshape(-1, 1))
# print(predicted)
# print(odds)
probability = logit2prob(logr, 2.46)
probability2 = logr.predict_proba(np.array([[2.46]]))
print(f"{probability[0][0] * 100:.2f}%")
print(f"{probability2[0][1] * 100:.2f}%")