import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler


# Part 1: Gradient Descent with 5 records (1 feature and 1 target)

X_small = np.array([[1], [2], [3], [4], [5]])
y_small = np.array([[2800], [2500], [2100], [1800], [1500]])

# Add the bias term
X_small_b = np.c_[np.ones((X_small.shape[0], 1)), X_small]

eta = 0.01  # Learning rate
n_iterations = 1000  # Number of iterations

# Random initialization of theta. You can also start with zeros.
np.random.seed(42)  # For reproducibility
theta_small = np.random.randn(2, 1)

cost_history = []
for iteration in range(n_iterations):
    # Calculate predictions
    y_predict = X_small_b.dot(theta_small)
    # Calculate the error (residuals)
    errors = y_predict - y_small
    # Calculate the gradient of the cost function with respect to theta
    gradients = 2/X_small.shape[0] * X_small_b.T.dot(errors)
    # Update theta by taking a step in the opposite direction of the gradient
    theta_small = theta_small - eta * gradients
    # Calculate MSE and store it for plotting
    mse = np.mean(errors**2)
    cost_history.append(mse)


print("\nFinal theta after Gradient Descent (small dataset):\n", theta_small)
print("Final MSE:", cost_history[-1])


# Part 2: Gradient Descent with a Large, Noisy, Multi-Feature Dataset


m = 100
bike_age_100 = 6 * np.random.rand(m, 1)  # Ages from 0 to 6 years
y_100 = -300 * bike_age_100 + 3000 + 100 * np.random.randn(m, 1) # Added noise

X_100_b = np.c_[np.ones((m, 1)), bike_age_100]


scaler_100 = StandardScaler()
X_100_scaled = scaler_100.fit_transform(X_100_b[:, 1:])
X_100_scaled_b = np.c_[np.ones((m, 1)), X_100_scaled]


# Reset hyperparameters for the larger problem
eta_100 = 0.01
n_iterations_100 = 2000


# Random initialization of theta
np.random.seed(42)
theta_100 = np.random.randn(2, 1)


cost_history_100 = []
for iteration in range(n_iterations_100):
    y_predict = X_100_scaled_b.dot(theta_100)
    errors = y_predict - y_100
    gradients = 2/m * X_100_scaled_b.T.dot(errors)
    theta_100 = theta_100 - eta_100 * gradients
    cost_history_100.append(np.mean(errors**2))

print("\nFinal theta after Gradient Descent (large dataset):\n", theta_100)
print("Final MSE:", cost_history_100[-1])


#part 3: Multiple Features (Age & Mileage)

m_multi = 100
bike_age_multi = 6 * np.random.rand(m_multi, 1)
bike_mileage_multi = 50000 * np.random.rand(m_multi, 1)
y_multi = -300 * bike_age_multi - 0.05 * bike_mileage_multi + 4000 + 50 * np.random.randn(m_multi, 1)

# Combine features and add the bias term
X_multi_b = np.c_[np.ones((m_multi, 1)), bike_age_multi, bike_mileage_multi]

# We will use simple manual scaling here.
scaler_multi = StandardScaler()
X_multi_scaled = scaler_multi.fit_transform(X_multi_b[:, 1:])
X_multi_scaled_b = np.c_[np.ones((m_multi, 1)), X_multi_scaled]

# Reset hyperparameters for the larger problem
eta_multi = 0.01
n_iterations_multi = 2000

# Random initialization of theta
np.random.seed(42)
theta_multi = np.random.randn(3, 1)

# Main Gradient Descent Loop for the multi-feature dataset
cost_history_multi = []
for iteration in range(n_iterations_multi):
    y_predict = X_multi_scaled_b.dot(theta_multi)
    errors = y_predict - y_multi
    gradients = 2/m_multi * X_multi_scaled_b.T.dot(errors)
    theta_multi = theta_multi - eta_multi * gradients
    cost_history_multi.append(np.mean(errors**2))

print("\nFinal theta after Gradient Descent (multi-feature dataset):\n", theta_multi)
print("Final MSE:", cost_history_multi[-1])



plt.figure(figsize=(10, 6))
plt.plot(range(len(cost_history)), cost_history, label="Small Dataset")
plt.plot(range(len(cost_history_100)), cost_history_100, label="100 Records (Scaled)")
plt.plot(range(len(cost_history_multi)), cost_history_multi, label="Multi-Feature (Scaled)")
plt.xlabel("Iteration")
plt.ylabel("Mean Squared Error (MSE)")
plt.title("Gradient Descent Learning Curves")
plt.legend()
plt.grid(True)
plt.show()