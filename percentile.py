import numpy as np

ages = [5,31,43,48,50,41,7,11,15,39,80,82,32,2,8,6,25,36,27,61,31]


c = np.percentile(ages, 90)

print(f"Percentile, {c}")

