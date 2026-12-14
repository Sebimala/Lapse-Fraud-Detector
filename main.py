import pandas as pd
from sklearn.tree import DecisionTreeRegressor

train_file_path = 'Sebimala/ml/train.json'
train_data = pd.read_json(train_file_path) 
train_data.columns
train_data = train_data.dropna(axis=0)

y = train_data['target']
x = train_data.drop(['target'], axis=1)

slop_model = DecisionTreeRegressor(random_state=1)

slop_model.fit(x, y)

print("Making predictions for the following 5 houses:")
print(x.head())
print("The predictions are")
print(slop_model.predict(x.head()))