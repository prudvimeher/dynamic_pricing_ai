import pandas as pd
import numpy as np

data = []

for i in range(1000):

    demand = np.random.randint(10,100)
    stock = np.random.randint(10,200)
    competitor_price = np.random.randint(200,2000)

    optimal_price = competitor_price + (demand*2) - (stock*0.5)

    data.append([
        demand,
        stock,
        competitor_price,
        optimal_price
    ])

df = pd.DataFrame(data, columns=[
    "demand",
    "stock",
    "competitor_price",
    "optimal_price"
])

df.to_csv("dataset.csv", index=False)

print("Dataset created successfully")