# Prediksi Durasi Film Netflix

## Deskripsi Proyek
Aplikasi ini merupakan sistem prediksi durasi film Netflix menggunakan algoritma Machine Learning. Aplikasi dibangun menggunakan Streamlit untuk memperkirakan durasi film berdasarkan informasi karakteristik film.

## Dataset
Dataset yang digunakan adalah Netflix Movies dengan lima atribut input:
- Tahun rilis
- Rating film
- Negara produksi
- Genre film
- Jumlah pemeran

Target prediksi adalah durasi film dalam satuan menit.

## Algoritma
Model yang digunakan adalah Random Forest Regressor dengan preprocessing data yang disimpan dalam bentuk pipeline menggunakan Joblib.

## Evaluasi Model
Hasil evaluasi model:
- MAE: 14.7141
- RMSE: 20.5203
- R²: 0.4052

## File Proyek
- `netflix_app.py`: kode aplikasi Streamlit.
- `model_netflix_pipeline.pkl`: model prediksi dan preprocessing.
- `requirements.txt`: daftar library yang dibutuhkan.
- `README.md`: dokumentasi proyek.

## Cara Menjalankan Aplikasi
1. Instal library menggunakan perintah `pip install -r requirements.txt`.
2. Jalankan aplikasi menggunakan perintah `streamlit run netflix_app.py`.
3. Aplikasi akan terbuka melalui browser.

## Link Aplikasi Online
https://prediksi-netflix-ujizyrljkdesmgqzrpb6j6.streamlit.app/
