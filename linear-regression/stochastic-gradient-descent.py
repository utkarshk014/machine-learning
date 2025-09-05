import numpy as np
import matplotlib.pyplot as plt



# Part 1: Stochastic Gradient Descent with 5 records (1 feature and 1 target)

X_small = np.array([[1], [2], [3], [4], [5]])
y_small = np.array([[2800], [2500], [2100], [1800], [1500]])
X_small_b = np.c_[np.ones((X_small.shape[0], 1)), X_small]
eta = 0.01
n_epochs = 1000
np.random.seed(42)
theta_small_sgd = np.random.randn(2, 1)

cost_history_small_sgd = []
for epoch in range(n_epochs):
    shuffled_indices = np.random.permutation(X_small.shape[0])
    X_shuffled = X_small_b[shuffled_indices]
    y_shuffled = y_small[shuffled_indices]
    for i in range(X_small.shape[0]):
        xi = X_shuffled[i:i+1]
        yi = y_shuffled[i:i+1]
        errors = xi.dot(theta_small_sgd) - yi
        gradients = 2 * xi.T.dot(errors)
        theta_small_sgd = theta_small_sgd - eta * gradients
        cost_history_small_sgd.append(np.mean(errors**2))

print("\nFinal theta (SGD):", theta_small_sgd.T)


# Part 2: Stochastic Gradient Descent with 100 records (1 feature and 1 target)

m = 100
bike_age_100 = 6 * np.random.rand(m, 1)
y_100 = -300 * bike_age_100 + 3000 + 100 * np.random.randn(m, 1)
X_100_b = np.c_[np.ones((m, 1)), bike_age_100]

from sklearn.preprocessing import StandardScaler
scaler_100 = StandardScaler()
X_100_scaled = scaler_100.fit_transform(X_100_b[:, 1:])
X_100_scaled_b = np.c_[np.ones((m, 1)), X_100_scaled]

eta_sgd_100 = 0.01
n_epochs_sgd_100 = 100
np.random.seed(42)
theta_sgd_100 = np.random.randn(2, 1)
cost_history_sgd_100 = []

for epoch in range(n_epochs_sgd_100):
    shuffled_indices = np.random.permutation(m)
    X_shuffled = X_100_scaled_b[shuffled_indices]
    y_shuffled = y_100[shuffled_indices]
    for i in range(m):
        xi = X_shuffled[i:i+1]
        yi = y_shuffled[i:i+1]
        errors = xi.dot(theta_sgd_100) - yi
        gradients = 2 * xi.T.dot(errors)
        theta_sgd_100 = theta_sgd_100 - eta_sgd_100 * gradients
        cost_history_sgd_100.append(np.mean(errors**2))

print("\nFinal theta (SGD 100 records):", theta_sgd_100.T)


# Part 3: Stochastic Gradient Descent with 100 records (2 features and 1 target)

m_multi = 100
bike_age_multi = 6 * np.random.rand(m_multi, 1)
bike_mileage_multi = 50000 * np.random.rand(m_multi, 1)
y_multi = -300 * bike_age_multi - 0.05 * bike_mileage_multi + 4000 + 50 * np.random.randn(m_multi, 1)
X_multi_b = np.c_[np.ones((m_multi, 1)), bike_age_multi, bike_mileage_multi]

scaler_multi = StandardScaler()
X_multi_scaled = scaler_multi.fit_transform(X_multi_b[:, 1:])
X_multi_scaled_b = np.c_[np.ones((m_multi, 1)), X_multi_scaled]

eta_sgd_multi = 0.01
n_epochs_sgd_multi = 100
np.random.seed(42)
theta_sgd_multi = np.random.randn(3, 1)
cost_history_sgd_multi = []

for epoch in range(n_epochs_sgd_multi):
    shuffled_indices = np.random.permutation(m_multi)
    X_shuffled = X_multi_scaled_b[shuffled_indices]
    y_shuffled = y_multi[shuffled_indices]
    for i in range(m_multi):
        xi = X_shuffled[i:i+1]
        yi = y_shuffled[i:i+1]
        errors = xi.dot(theta_sgd_multi) - yi
        gradients = 2 * xi.T.dot(errors)
        theta_sgd_multi = theta_sgd_multi - eta_sgd_multi * gradients
        cost_history_sgd_multi.append(np.mean(errors**2))

print("\nFinal theta (SGD multi-feature):", theta_sgd_multi.T)



plt.figure(figsize=(10, 6))
plt.plot(range(len(cost_history_small_sgd)), cost_history_small_sgd, label="SGD (Small)")
plt.plot(range(len(cost_history_sgd_100)), cost_history_sgd_100, label="SGD (100 Records)")
plt.plot(range(len(cost_history_sgd_multi)), cost_history_sgd_multi, label="SGD (Multi-Feature)")

plt.xlabel("Iteration (Gradient Update Step)")
plt.ylabel("Mean Squared Error (MSE)")
plt.title("Gradient Descent Learning Curves: Batch vs. Stochastic")
plt.legend()
plt.grid(True)
plt.show()