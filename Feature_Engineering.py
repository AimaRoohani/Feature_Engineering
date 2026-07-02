import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

x = np.array([
    [18, 50],
    [20, 60],
    [22, 65],
    [24, 70],
    [26, 75],
    [28, 80],
    [30, 85],
    [32, 90]
])
y = np.array([
    0,
    0,
    0,
    1,
    1,
    1,
    1,
    1
])

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.25,
    random_state=42
)

model = SVC()

model.fit(x_train, y_train)

predictions = model.predict(x_test)

accuracy = accuracy_score(y_test, predictions)
print("Accuracy without scaling:", accuracy)

scaler = StandardScaler()

x_train_scaled = scaler.fit_transform(x_train)

x_test_scaled = scaler.transform(x_test)

model = SVC()

model.fit(x_train_scaled, y_train)

predictions = model.predict(x_test_scaled)

accuracy = accuracy_score(y_test, predictions)

print("Accuracy with scaling:", accuracy)
