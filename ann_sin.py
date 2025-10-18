import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Data
x = np.linspace(0, 2*np.pi, 200)
y = np.sin(x)

# Model
model = Sequential([
    Dense(10, activation='tanh', input_shape=(1,)),
    Dense(1)
])

# Compile & train
model.compile(optimizer='adam', loss='mse')
history = model.fit(x, y, epochs=300, verbose=0, validation_split=0.1)

# Predict
y_pred = model.predict(x, verbose=0).flatten()
mse = np.mean((y - y_pred)**2)
print(f"Nilai MSE = {mse:.6f}")

# Plot hasil
plt.figure()
plt.plot(x, y, label='sin(x) asli')
plt.plot(x, y_pred, '--', label='prediksi ANN')
plt.legend(); plt.xlabel('x'); plt.ylabel('y')
plt.title('Aproksimasi sin(x) menggunakan ANN')
plt.savefig('ann_prediksi.png')
plt.show()

# Plot loss training
plt.figure()
plt.plot(history.history['loss'], label='loss train')
plt.plot(history.history['val_loss'], label='loss val')
plt.xlabel('epoch'); plt.ylabel('MSE'); plt.legend()
plt.title('Training Loss')
plt.savefig('ann_loss.png')
plt.show()
