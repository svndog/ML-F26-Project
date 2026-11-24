# Support Vector Machine Classification

# this function is used to classify large fires (Area > 0) from small fires.

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('QtAgg')
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import KFold
from sklearn.model_selection import GridSearchCV

from data import *
# get data
df = load_data()

feat= get_features(df)
X = np.array(df[feat])

Y = np.array(df["fire"])


# Partition data into train and test
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, train_size=0.2, random_state=25, stratify=Y)

# Create SVM pipeline
pl = make_pipeline(StandardScaler(), SVC())

# Set grid parameters
param_grid = {"svc__kernel":["linear","rbf"], "svc__C": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100], "svc__gamma": ["scale", 100, 10, 1, 0.1, 0.01]}

# Define KFolds
kf = KFold(n_splits=5, shuffle=True, random_state=25)

# do grid search to tune hyperparameters
grid = GridSearchCV(estimator=pl, param_grid=param_grid, cv=kf, scoring="accuracy", n_jobs=-1, return_train_score=True)

grid.fit(X_train, Y_train)

print(f"Best Parameters: {grid.best_params_}")
print(f"Best Mean CV Accuracy: {grid.best_score_:.3f}")
print(f"Held-out Test Accuracy: {grid.score(X_test, Y_test):.3f}")






