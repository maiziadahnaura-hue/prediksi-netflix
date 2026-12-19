
import streamlit as st
import pandas as pd
import joblib
import os

# Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi Durasi Film Netflix",
    page_icon="🎬",
    layout="centered"
)

MODEL_PATH = "model_netflix_pipeline.pkl"

# Memuat model menggunakan caching
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

# Judul aplikasi
st.title("🎬 Prediksi Durasi Film Netflix")
st.write(
    "Masukkan informasi film untuk memperoleh "
    "estimasi durasi film dalam satuan menit."
)

# Memeriksa keberadaan file model
if not os.path.exists(MODEL_PATH):
    st.error(
        f"File model '{MODEL_PATH}' tidak ditemukan. "
        "Pastikan file berada satu folder dengan aplikasi."
    )
    st.stop()

try:
    model = load_model()

    # Mengambil kategori dari model
    preprocessor = model.named_steps["preprocessor"]
    encoder = preprocessor.named_transformers_["cat"]

    rating_options = list(encoder.categories_[0])
    country_options = list(encoder.categories_[1])
    genre_options = list(encoder.categories_[2])

    st.subheader("Informasi Film")

    # Lima input pengguna
    release_year = st.number_input(
        "Tahun Rilis",
        min_value=1900,
        max_value=2030,
        value=2020,
        step=1
    )

    rating = st.selectbox(
        "Rating Film",
        rating_options
    )

    country = st.selectbox(
        "Negara Produksi",
        country_options
    )

    genre = st.selectbox(
        "Genre Film",
        genre_options
    )

    cast_count = st.number_input(
        "Jumlah Pemeran",
        min_value=0,
        max_value=100,
        value=5,
        step=1
    )

    # Tombol prediksi
    if st.button("Prediksi Durasi Film"):

        if release_year <= 0:
            st.warning("Tahun rilis tidak valid.")

        else:
            try:
                data_baru = pd.DataFrame([{
                    "release_year": release_year,
                    "rating": rating,
                    "country_main": country,
                    "genre_main": genre,
                    "cast_count": cast_count
                }])

                hasil = model.predict(data_baru)[0]

                # Menampilkan hasil
                st.subheader("Hasil Prediksi")

                st.success(
                    f"Estimasi durasi film: "
                    f"{hasil:.2f} menit"
                )

                st.info(
                    f"Estimasi durasi sekitar "
                    f"{hasil / 60:.2f} jam."
                )

                # Visualisasi
                grafik = pd.DataFrame({
                    "Informasi": ["Durasi Prediksi"],
                    "Menit": [hasil]
                })

                st.bar_chart(
                    grafik.set_index("Informasi")
                )

                st.caption(
                    "Hasil merupakan estimasi model "
                    "berdasarkan pola data pelatihan."
                )

            except Exception as e:
                st.error(f"Prediksi gagal dilakukan: {e}")

    # Informasi model
    with st.expander("Informasi Model"):
        st.write("Algoritma: Random Forest Regressor")
        st.write("Dataset: Netflix Movies")
        st.write("Jumlah fitur input: 5")
        st.write("Target: Durasi film dalam menit")
        st.write("MAE: 14.7141")
        st.write("RMSE: 20.5203")
        st.write("R²: 0.4052")

except Exception as e:
    st.error(f"Terjadi kesalahan saat memuat model: {e}")
