import matplotlib.pyplot as plt
import numpy as np
from sklearn import metrics

actual = np.random.binomial(1, .9, size=1000)
predicted = np.random.binomial(1, .9, size=1000)

confusion_matrix = metrics.confusion_matrix(actual, predicted)

cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix=confusion_matrix, display_labels= [0, 1])

cm_display.plot()
# plt.show()

accuracy = metrics.accuracy_score(actual, predicted)
precision = metrics.precision_score(actual, predicted)
sensitivity = metrics.recall_score(actual, predicted)
specificity = metrics.recall_score(actual, predicted, pos_label=0)
f1_score = metrics.f1_score(actual, predicted)

# print("Accuracy", accuracy)
# print("Precision", precision)
# print("Sensitivity", sensitivity)
# print("Specificity", specificity)
# print("F1_score", f1_score)
print("Accuracy", accuracy, "Precision", precision, "Sensitivity", sensitivity, "Specificity", specificity, "F1_score", f1_score)
