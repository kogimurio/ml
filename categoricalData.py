import pandas as pd
from sklearn.linear_model import LinearRegression

cars = pd.read_csv("data.csv")
ohe_cars = pd.get_dummies(cars[['Car']])

X = pd.concat([cars[['Volume', 'Weight']], ohe_cars], axis=1)
y = cars['CO2']

regr = LinearRegression()
regr.fit(X, y)

##predict the CO2 emission of a VW where the weight is 2300kg, and the volume is 1300cm3:
predictedCO2 = regr.predict([[2300, 1300, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0]])

# print(predictedCO2)

colors = pd.DataFrame({'color': ['blue', 'red', 'green']})

dummies = pd.get_dummies(colors, drop_first=True)
dummies['colors'] = colors['color']
print(dummies)
