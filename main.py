import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

data = pd.DataFrame({
    "area":[1000,1200,1500,1800,2000,2200],
    "bedrooms":[2,2,3,3,4,4],
    "price":[25,30,40,48,60,68]
})

X = data[["area","bedrooms"]]
y = data["price"]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

model = LinearRegression()
model.fit(X_train,y_train)

pred = model.predict(X_test)
print("MAE:", mean_absolute_error(y_test,pred))

new_house = [[1600,3]]
print("Predicted Price:", model.predict(new_house)[0])
