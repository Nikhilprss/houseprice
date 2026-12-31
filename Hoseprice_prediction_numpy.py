
import numpy as np

# STEP 1: Training data
# X = House size (in 1000 sq.ft.)
# y = House price (in lakhs)

X = np.array([800, 1000, 1200, 1400, 1600]) / 1000
y = np.array([40, 48, 55, 63, 70])

# STEP 2: Initialize parameters
# theta0 = Intercept
# theta1 = Slope

theta0 = 0.0
theta1 = 0.0

# Learning rate controls how much parameters change
alpha = 0.01

# Number of times the model learns
iterations = 5000

# Number of training examples
m = len(X)

# STEP 3: Gradient Descent
for i in range(iterations):

    # Formula: h(x) = theta0 + theta1 * x
    # Predicted house price
    h = theta0 + theta1 * X

    # Formula: Error = Predicted price - Actual price
    error = h - y

    # STEP 4: Cost Function
    # J(theta) = (1 / 2m) * Sum (h(x) - y)^2
    J = (1 / (2 * m)) * np.sum(error ** 2)

    # STEP 5: Calculate gradients
    # Partial derivative with respect to theta0
    # dJ/dtheta0 = (1/m) * Sum(h(x) - y)
    d_theta0 = (1 / m) * np.sum(error)

    # Partial derivative with respect to theta1
    # dJ/dtheta1 = (1/m) * Sum((h(x) - y) * x)
    d_theta1 = (1 / m) * np.sum(error * X)

    # STEP 6: Update parameters using Gradient Descent
    # theta := theta - alpha * gradient
    theta0 = theta0 - alpha * d_theta0
    theta1 = theta1 - alpha * d_theta1

# STEP 7: Display the trained model
print("Training completed")
print("Cost:", J)
print("Theta0:", theta0)
print("Theta1:", theta1)

# STEP 8: Predict a new house price
new_house_size = 1.5  # 1500 sq.ft.

# Formula: h(x) = theta0 + theta1 * x
predicted_price = theta0 + theta1 * new_house_size

print("House Size:", new_house_size * 1000, "sq.ft.")
print("Predicted Price:", round(predicted_price, 2), "Lakhs")
