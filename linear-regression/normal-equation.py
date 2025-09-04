# working with sample data that I created just for the sake of understanding the concept

# creating a sample data of 5 records with 1 feature and 1 target

import numpy as np
import matplotlib.pyplot as plt

bike_age_small = np.array([[1], [2], [3], [4], [5]])  # Years
bike_price_small = np.array([[2800], [2500], [2100], [1800], [1500]])  

bike_age_b_small = np.c_[np.ones((bike_age_small.shape[0], 1)), bike_age_small]

print("--- Manual Calculation Section ---")
print("Original X (with bias):\n", bike_age_b_small)
print("\nOriginal y:\n", bike_price_small)

# The Normal Equation formula is: theta_best = inv(X_b.T * X_b) * X_b.T * y

# 1. Calculate the transpose of X_b: (X_b.T)
X_b_T_small = bike_age_b_small.T
print("\n1. Transpose of X_b (X_b.T):\n", X_b_T_small)

# 2. Calculate the dot product of (X_b.T) and X_b: (X_b.T * X_b)
# This results in a 2x2 matrix.
X_b_T_dot_X_b_small = X_b_T_small.dot(bike_age_b_small)
print("\n2. Dot product of X_b.T and X_b:\n", X_b_T_dot_X_b_small)

# 3. Calculate the inverse of the result from step 2: inv(X_b.T * X_b)
X_b_T_dot_X_b_inv_small = np.linalg.inv(X_b_T_dot_X_b_small)
print("\n3. Inverse of the result:\n", X_b_T_dot_X_b_inv_small)

# 4. Calculate the dot product of (X_b.T) and y: (X_b.T * y)
X_b_T_dot_y_small = X_b_T_small.dot(bike_price_small)
print("\n4. Dot product of X_b.T and y:\n", X_b_T_dot_y_small)

# 5. Final calculation: theta_best = (inv(X_b.T * X_b)) * (X_b.T * y)
theta_best_small = X_b_T_dot_X_b_inv_small.dot(X_b_T_dot_y_small)
print("\n5. Final calculated theta (manual & code should match):\n", theta_best_small)


#Part 2: Introducing Noise with 100 Random Records (1 feature and 1 target)


m = 100
bike_age_large = 6 * np.random.rand(m, 1)  # Ages from 0 to 6 years
y_large = -300 * bike_age_large + 3000 + 100 * np.random.randn(m, 1) # Added noise


# Add the bias term.
bike_age_b_large = np.c_[np.ones((m, 1)), bike_age_large]

theta_best_large_noisy = np.linalg.inv(bike_age_b_large.T.dot(bike_age_b_large)).dot(bike_age_b_large.T).dot(y_large)
print("\nTheta best for the noisy dataset:\n", theta_best_large_noisy)


# Part 3: Multiple Features (Age & Mileage)

m = 100
bike_age = 6 * np.random.rand(m, 1)  # Years
bike_mileage = 50000 * np.random.rand(m, 1) # Miles

y_multi = -300 * bike_age - 0.05 * bike_mileage + 4000 + 50 * np.random.randn(m, 1)


# Combine both features and the bias term into a single matrix.
X_multi_b = np.c_[np.ones((m, 1)), bike_age, bike_mileage]

theta_best_multi = np.linalg.inv(X_multi_b.T.dot(X_multi_b)).dot(X_multi_b.T).dot(y_multi)
print("\nTheta best for the multi-feature dataset (3 parameters):\n", theta_best_multi)


# plot some graphs

X_large_plot = np.array([[0], [6]])
X_large_b_plot = np.c_[np.ones((2, 1)), X_large_plot]
y_predict_large = X_large_b_plot.dot(theta_best_large_noisy)

plt.figure(figsize=(10, 6))
plt.scatter(bike_age_large, y_large, label="Noisy Data (Bike Age vs. Price)")
plt.plot(X_large_plot, y_predict_large, "r-", label="Normal Equation Fit")
plt.xlabel("Bike Age (Years)")
plt.ylabel("Bike Price (USD)")
plt.title("Linear Regression with Normal Equation")
plt.legend()
plt.grid(True)
plt.show()