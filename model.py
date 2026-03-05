import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import pickle

df = pd.read_csv("dataset.csv")

X = df[["demand","stock","competitor_price"]]
y = df["optimal_price"]

model = RandomForestRegressor()
model.fit(X,y)

pickle.dump(model,open("pricing_model.pkl","wb"))