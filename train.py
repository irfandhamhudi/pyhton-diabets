import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, Flatten, Dropout
import joblib
import os

# --------------------- Konfigurasi ---------------------
DATA_PATH = "NHANES_age_prediction.csv"  # Sesuaikan path dataset jika berbeda
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
CNN_MODEL_PATH = os.path.join(MODEL_DIR, "cnn_diabetes_model.h5")
MLP_MODEL_PATH = os.path.join(MODEL_DIR, "mlp_diabetes_model.h5")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.txt")

# --------------------- Load dan Preprocessing Data ---------------------
print("Memuat dataset...")
data = pd.read_csv(DATA_PATH)

# Filter hanya diabetes (1) dan non-diabetes (2 → 0)
data = data[data['DIQ010'].isin([1, 2])]
data['DIQ010'] = data['DIQ010'].map({1: 1, 2: 0})

features = ['LBXGLU', 'LBXIN', 'BMXBMI', 'RIDAGEYR']
data = data.dropna(subset=features + ['DIQ010'])

X = data[features].values
y = data['DIQ010'].values

# Normalisasi
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Simpan scaler
joblib.dump(scaler, SCALER_PATH)
print(f"Scaler disimpan di {SCALER_PATH}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# Reshape untuk CNN
X_train_cnn = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test_cnn = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

# --------------------- Model CNN ---------------------
print("Melatih model CNN...")
cnn_model = Sequential([
    Conv1D(32, kernel_size=2, activation='relu', input_shape=(4, 1)),
    Dropout(0.3),
    Flatten(),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])
cnn_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
cnn_model.fit(X_train_cnn, y_train, epochs=30, batch_size=32, validation_split=0.2, verbose=1)

cnn_acc = cnn_model.evaluate(X_test_cnn, y_test, verbose=0)[1]
cnn_model.save(CNN_MODEL_PATH)
print(f"Model CNN disimpan di {CNN_MODEL_PATH} (Akurasi test: {cnn_acc:.4f})")

# --------------------- Model MLP ---------------------
print("Melatih model MLP...")
mlp_model = Sequential([
    Dense(128, activation='relu', input_shape=(4,)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])
mlp_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
mlp_model.fit(X_train, y_train, epochs=30, batch_size=32, validation_split=0.2, verbose=1)

mlp_acc = mlp_model.evaluate(X_test, y_test, verbose=0)[1]
mlp_model.save(MLP_MODEL_PATH)
print(f"Model MLP disimpan di {MLP_MODEL_PATH} (Akurasi test: {mlp_acc:.4f})")

# --------------------- Tentukan Model Terbaik ---------------------
best_model = "CNN" if cnn_acc >= mlp_acc else "MLP"
with open(BEST_MODEL_PATH, "w") as f:
    f.write(best_model)

print(f"\nModel terbaik: {best_model} (CNN: {cnn_acc:.4f}, MLP: {mlp_acc:.4f})")
print("Pelatihan selesai. File model berada di folder 'models/'.")