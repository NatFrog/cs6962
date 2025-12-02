import energyusage

import numpy as np
import tempfile


from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from pandas import json_normalize
import matplotlib.pyplot as plt





energyusage.evaluate(linear_regression, locations = ["North Central Sweden", "Orkney Island", "Ethiopia", "Prince Edward Island", "Southeast Norway"], pdf=True)
# returns 102,334,155


def linear_regression(n):
   # 1. Generate Synthetic Data
   # In a real-world scenario, you would load your data from a CSV, database, etc.
   np.random.seed(42)  # for reproducibility
   X = 2 * np.random.rand(100, 1)  # Independent variable (feature)
   y = 4 + 3 * X + np.random.randn(100, 1)  # Dependent variable (target) with some noise


   # 2. Split Data into Training and Testing Sets
   # 80% for training, 20% for testing
   X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


   # 3. Create and Train the Simple Linear Regression Model
   model = LinearRegression()
   model.fit(X_train, y_train)


   # 4. Make Predictions on the Test Set
   y_pred = model.predict(X_test)


   # 5. Evaluate the Model
   mse = mean_squared_error(y_test, y_pred)
   print(f"Mean Squared Error (MSE) on the test set: {mse:.2f}")
   print(f"Model Intercept (b0): {model.intercept_[0]:.2f}")
   print(f"Model Coefficient (b1): {model.coef_[0][0]:.2f}")
   return 1
