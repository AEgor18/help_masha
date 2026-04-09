import numpy as np
import joblib
from tensorflow.keras.models import load_model

model = load_model("crisis_model.h5")
scaler = joblib.load("scaler.pkl")

print("Введите экономические показатели:")

gdp = float(input("Рост ВВП (%): "))
inflation = float(input("Инфляция (%): "))
unemployment = float(input("Безработица (%): "))
rate = float(input("Ставка (%): "))
debt = float(input("Долг к ВВП (%): "))
market = float(input("Изменение рынка (%): "))

X = np.array([[gdp, inflation, unemployment, rate, debt, market]])
X_scaled = scaler.transform(X)

pred = model.predict(X_scaled)[0][0]

print("\nВероятность кризиса:", round(pred, 3))

if pred > 0.5:
    print("⚠️ Ожидается кризис")
else:
    print("✅ Кризиса нет")