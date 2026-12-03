import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Data
data = {
    'Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Marks': [20, 30, 35, 45, 50, 60, 65, 75, 85, 95]
}
df = pd.DataFrame(data)

# Train Model
X = df[['Hours']]
y = df['Marks']
model = LinearRegression()
model.fit(X, y)

print("Model trained!")
print("Formula: Marks =", model.coef_[0], "* Hours +", model.intercept_)

# Prediction
for h in [3, 6, 7.5, 9]:
    print(h, "hours ->", model.predict([[h]])[0], "marks")

# Graph
plt.scatter(df['Hours'], df['Marks'], color='blue', label='Real Data')
plt.plot(df['Hours'], model.predict(df[['Hours']]), color='red', label='Prediction Line')
plt.xlabel('Hours Studied')
plt.ylabel('Marks')
plt.title('Hours vs Marks')
plt.legend()
plt.show()
