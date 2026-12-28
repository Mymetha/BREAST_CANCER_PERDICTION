# Import Libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer

# Load Dataset

data = load_breast_cancer()

X = data.data
y = data.target

# Display Dataset Information

print("Dataset Shape:", X.shape)
print("Target Shape:", y.shape)

print("Feature Names:")
print(data.feature_names)

print("Target Names:")
print(data.target_names)
# Import train_test_split

from sklearn.model_selection import train_test_split

# Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Display Shapes

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

print("Training Labels:", y_train.shape)
print("Testing Labels:", y_test.shape)
from sklearn.preprocessing import StandardScaler

# Create Scaler
scaler = StandardScaler()

# Scale Training Data
X_train = scaler.fit_transform(X_train)

# Scale Testing Data
X_test = scaler.transform(X_test)

print("Feature Scaling Completed!")
print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
# Create ANN Model

model = Sequential()

# Input Layer and Hidden Layer 1
model.add(Dense(16, activation='relu', input_shape=(30,)))

# Hidden Layer 2
model.add(Dense(8, activation='relu'))

# Output Layer
model.add(Dense(1, activation='sigmoid'))

print(model.summary())
# Import TensorFlow

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Create ANN Model

model = Sequential()

# Hidden Layer 1
model.add(Dense(16, activation='relu', input_shape=(30,)))

# Hidden Layer 2
model.add(Dense(8, activation='relu'))

# Output Layer
model.add(Dense(1, activation='sigmoid'))

# Display Model
model.summary()
# Compile ANN Model

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)
# Train ANN Model
history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=16,
    validation_split=0.2
)

print("Model Training Completed!")
# Evaluate ANN Model
loss, accuracy = model.evaluate(X_test, y_test)

print("Test Loss:", loss)
print("Test Accuracy:", accuracy * 100, "%")
# Model Training
history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=16,
    validation_split=0.2
)

print("Model Training Completed!")