#import lib
import numpy as np
import pandas as pd
import matplotlib.pyplot as Plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

#explore the dataset
df = pd.read_csv("Housing.csv")
print(df.head())
print(df.shape)
print(df.columns)
print(df.info())
print(df.describe())
X = df[["area", "bedrooms", "bathrooms", "stories", "parking"]]
y = df["price"]
X = df[["area", "bedrooms"]]

#split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

#evaluate the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

#display th model

print("Intercept:", model.intercept_)
for feature, coefficient in zip(X.columns, model.coef_):
    print(feature, ":", coefficient)

#Visualize actual vs predicted prices
Plt.figure(figsize=(8, 5))
Plt.scatter(y_test, y_pred, color="blue")
Plt.xlabel("Actual House Prices")
Plt.ylabel("Predicted House Prices")
Plt.title("Actual vs Predicted House Prices")
Plt.show()
