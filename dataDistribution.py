import numpy as np
import matplotlib.pyplot as plt

d = np.random.uniform(0.0, 5.0, 250)

plt.hist(d, 5)
plt.show()
