
import numpy as np
from sklearn.linear_model import LinearRegression

# STEP 1: Training data
# X = House size (in sq.ft.)
# y = House price (in lakhs)

X = np.array([800, 1000, 1200, 1400, 1600]).reshape(-1, 1)
y = np.array([40, 48, 55, 63, 70])

# STEP 2: Create Linear Regression model
model = LinearRegression()

# STEP 3: Train the model
# Scikit-learn calculates the best slope and intercept
model.fit(X, y)

# STEP 4: Display learned parameters
print("Training completed")
print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)

# STEP 5: Predict a new house price
new_house_size = np.array([[1500]])

predicted_price = model.predict(new_house_size)

print("House Size:", new_house_size[0][0], "sq.ft.")
print("Predicted Price:", round(predicted_price[0], 2), "Lakhs")
