import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import pickle

# Load dataset
data = pd.read_csv("Housing.csv")

# Features
X = data[['area', 'bedrooms', 'bathrooms']]
y = data['price']

# Train Random Forest model
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X, y)

# Save model
pickle.dump(model, open("model.pkl", "wb"))

print("Random Forest model trained successfully!")