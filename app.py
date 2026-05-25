import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Dataset
data = {
    'Area': [1000, 1200, 1500, 1800, 2000],
    'Price': [2000000, 2500000, 3000000, 3500000, 4000000]
}

# Create DataFrame
df = pd.DataFrame(data)

# Features and target
X = df[['Area']]
y = df['Price']

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
pickle.dump(model, open('model.pkl', 'wb'))

print("House Price Prediction Model Trained Successfully")