import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

import joblib

# ---------------------------
# 1. Генерация данных
# ---------------------------

np.random.seed(42)
n = 1000

data = []

for _ in range(n):
    crisis = np.random.choice([0, 1])

    if crisis == 0:  # нормальная экономика
        row = [
            np.random.normal(3, 1),    # рост ВВП
            np.random.normal(2, 1),    # инфляция
            np.random.normal(5, 1),    # безработица
            np.random.normal(3, 1),    # ставка
            np.random.normal(60, 10),  # долг
            np.random.normal(5, 3)     # рынок
        ]

    else:  # кризис
        row = [
            np.random.normal(-2, 1),   # падение ВВП
            np.random.normal(8, 2),    # высокая инфляция
            np.random.normal(10, 2),   # безработица
            np.random.normal(7, 2),    # ставка
            np.random.normal(100, 20), # долг
            np.random.normal(-10, 5)   # рынок падает
        ]

    row.append(crisis)
    data.append(row)

columns = [
    "gdp_growth",
    "inflation",
    "unemployment",
    "interest_rate",
    "debt_to_gdp",
    "stock_index_change",
    "crisis"
]

df = pd.DataFrame(data, columns=columns)
df.to_csv("crisis_dataset.csv", index=False)

print("Датасет создан")

# ---------------------------
# 2. Подготовка данных
# ---------------------------

X = df.drop("crisis", axis=1)
y = df["crisis"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------
# 3. Архитектура нейросети
# ---------------------------

model = Sequential([
    Dense(32, activation='relu', input_shape=(X.shape[1],)),
    Dense(16, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')  # бинарная классификация
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ---------------------------
# 4. Обучение
# ---------------------------

history = model.fit(
    X_train_scaled, y_train,
    epochs=40,
    batch_size=16,
    validation_split=0.2,
    verbose=1
)

# ---------------------------
# 5. График ошибки
# ---------------------------

plt.plot(history.history['loss'], label='train loss')
plt.plot(history.history['val_loss'], label='val loss')
plt.title("График ошибки")
plt.legend()
plt.show()

# ---------------------------
# 6. Оценка
# ---------------------------

loss, acc = model.evaluate(X_test_scaled, y_test)
print("Accuracy:", acc)

# ---------------------------
# 7. Сохранение
# ---------------------------

joblib.dump(scaler, "scaler.pkl")
model.save("crisis_model.h5")

print("Модель сохранена")