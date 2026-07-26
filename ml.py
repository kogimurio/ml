import numpy as np
from scipy import stats

speed = [32,111,138,28,59,77,97]


ages = [5,31,43,48,50,41,7,11,15,39,80,82,32,2,8,6,25,36,27,61,31]

x = np.mean(speed)

y = np.median(speed)

z = stats.mode(speed)

a = np.std(speed)

b = np.var(speed)

c = np.percentile(ages, 90)

print(f"The average value, {x}")

print(f"The mid point value, {y}")

print(f"The most common value, {z}")

print(f"Standard deviation, {a}")

print(f"The variance, {b}")

print(f"Percentile, {c}")
