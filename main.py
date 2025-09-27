# main.py
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

# Inisialisasi aplikasi FastAPI dengan nama "Neuro"
app = FastAPI(title="Neuro AI API", description="AI untuk prediksi spesies bunga Iris.")

# Muat "otak" Neuro yang sudah dilatih
model = joblib.load('model_iris.pkl')
# Nama spesies sesuai urutan target di dataset Iris (0=setosa, 1=versicolor, 2=virginica)
species_names = ['setosa', 'versicolor', 'virginica']

# Definisikan struktur data untuk input
class IrisFeatures(BaseModel):
    sepal_length: float # panjang kelopak
    sepal_width: float  # lebar kelopak
    petal_length: float # panjang mahkota
    petal_width: float  # lebar mahkota

# Membuat endpoint utama
@app.get("/")
def read_root():
    return {"message": "Selamat datang di API untuk Neuro, AI prediksi bunga Iris."}

# Membuat endpoint untuk prediksi
@app.post("/predict")
def predict_iris(features: IrisFeatures):
    input_data = [[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width
    ]]
    
    prediction_idx = model.predict(input_data)[0]
    predicted_species = species_names[prediction_idx]
    
    return {
        "input_features": features.dict(),
        "predicted_species_index": int(prediction_idx),
        "predicted_species_name": predicted_species
    }