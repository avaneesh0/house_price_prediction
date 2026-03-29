import pandas as pd 
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

train_df = pd.read_csv("data/train.csv")

x = train_df[train_df["LotArea"] < 17673][["LotArea"]]
y = train_df[train_df["LotArea"] < 17673]["SalePrice"]
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model = LinearRegression()

prediction = model.fit(X_train, y_train)


pred = prediction.predict(X_test)


print(f"shape of x {X_train.shape}->  test : {X_test.shape}")
print(f"shape of x2 {X_train.shape}->  test : {X_test.shape}")

MAE = mean_absolute_error(y_test, pred)

MSE = mean_squared_error(y_test, pred)

RMSE = np.sqrt(mean_squared_error(y_test, pred))

RS2 = r2_score(y_test, pred)



print(f"MAE without outlier : {MAE} ")

print(f"MSA without outlier : {MSE} ")

print(f"RMSA without outlier : {RMSE} ")

print(f"RS without outlier : {RS2} ")