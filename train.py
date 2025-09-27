# train.py
# Tugas skrip ini: Melatih model AI dan menyimpannya dalam sebuah file.

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

print("--- Memulai proses training AI 'Neuro' ---")

# 1. Memuat dataset Iris
iris = load_iris()
X, y = iris.data, iris.target
df = pd.DataFrame(data=X, columns=iris.feature_names)
df['species'] = y

# Simpan ke CSV untuk referensi (opsional, tapi bagus untuk dilihat)
df.to_csv('data_iris.csv', index=False)
print("Dataset Iris telah dimuat dan disimpan ke data_iris.csv")

# 2. Memisahkan data untuk training dan testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Data dibagi: {len(X_train)} untuk training, {len(X_test)} untuk testing.")

# 3. Membuat dan melatih model AI
# Kita menggunakan RandomForest, algoritma yang andal untuk klasifikasi
model = RandomForestClassifier(n_estimators=100, random_state=42)
print("Model RandomForestClassifier dibuat. Memulai training...")
model.fit(X_train, y_train)
print("Training selesai.")

# 4. Mengevaluasi akurasi model (opsional)
accuracy = model.score(X_test, y_test)
print(f"Akurasi model: {accuracy:.2f}")

# 5. Menyimpan model yang sudah dilatih
# Ini adalah "otak" dari Neuro yang akan kita gunakan nanti
joblib.dump(model, 'model_iris.pkl')
print("--- Model AI 'Neuro' telah dilatih dan disimpan sebagai model_iris.pkl ---")