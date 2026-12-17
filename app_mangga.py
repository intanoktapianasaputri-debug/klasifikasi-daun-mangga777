import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

# =========================================================
# PENGATURAN APLIKASI
# =========================================================
st.set_page_config(
    page_title="Klasifikasi Penyakit Daun Mangga",
    page_icon="🌿",
    layout="wide"
)

MODEL_PATH = "model_mangga.keras"
IMG_SIZE = (160, 160)

# Urutan kelas mengikuti train_ds.class_names pada proses pelatihan.
CLASS_NAMES = [
    "Anthracnose",
    "Bacterial Canker",
    "Cutting Weevil",
    "Die Back",
    "Gall Midge",
    "Healthy",
    "Powdery Mildew",
    "Sooty Mould"
]

# =========================================================
# MEMUAT MODEL
# =========================================================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error("Model gagal dimuat. Pastikan file model_mangga.keras ada di folder utama repository.")
    st.code(str(e))
    st.stop()

# Pastikan jumlah output model sesuai dengan jumlah kelas.
try:
    output_count = int(model.output_shape[-1])
except Exception:
    output_count = None

if output_count != len(CLASS_NAMES):
    st.error(
        f"Jumlah output model ({output_count}) tidak sama dengan jumlah kelas "
        f"yang ditulis di aplikasi ({len(CLASS_NAMES)}). Periksa urutan dan nama kelas."
    )
    st.stop()

# =========================================================
# SIDEBAR / NAVIGASI
# =========================================================
st.sidebar.title("🌿 MangoLeaf")
st.sidebar.caption("Sistem Klasifikasi Penyakit Daun Mangga")
page = st.sidebar.radio(
    "Navigasi",
    ["Beranda", "Klasifikasi", "Tentang Model"]
)

st.sidebar.divider()
st.sidebar.caption("Proyek Machine Learning")

# =========================================================
# BERANDA
# =========================================================
if page == "Beranda":
    st.title("Klasifikasi Penyakit Daun Mangga")
    st.write(
        "Aplikasi ini digunakan untuk mengidentifikasi kondisi daun mangga "
        "berdasarkan citra yang diunggah menggunakan model CNN dengan "
        "arsitektur MobileNetV2 dan pendekatan *transfer learning*."
    )

    st.subheader("Delapan kategori klasifikasi")
    cols = st.columns(4)
    for i, name in enumerate(CLASS_NAMES):
        cols[i % 4].info(name)

    st.info(
        "Pilih menu **Klasifikasi** pada sidebar untuk mengunggah gambar daun mangga."
    )

# =========================================================
# KLASIFIKASI
# =========================================================
elif page == "Klasifikasi":
    st.title("Klasifikasi Gambar Daun Mangga")
    st.write("Unggah satu gambar daun mangga dalam format JPG, JPEG, atau PNG.")

    uploaded_file = st.file_uploader(
        "Pilih gambar daun",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")

            left, right = st.columns([1, 1], gap="large")

            with left:
                st.subheader("Gambar yang diunggah")
                st.image(image, use_container_width=True)

            with right:
                st.subheader("Hasil Prediksi")

                # Model menerima piksel RGB dalam rentang 0-255.
                # preprocess_input TIDAK dipanggil di sini karena sudah
                # menjadi bagian dari arsitektur model saat pelatihan.
                resized_image = image.resize(IMG_SIZE)
                image_array = np.asarray(resized_image, dtype=np.float32)
                image_array = np.expand_dims(image_array, axis=0)

                with st.spinner("Model sedang menganalisis gambar..."):
                    probabilities = model.predict(image_array, verbose=0)[0]

                # Validasi sederhana keluaran model.
                if len(probabilities) != len(CLASS_NAMES):
                    st.error("Jumlah probabilitas prediksi tidak sesuai dengan daftar kelas.")
                    st.stop()

                predicted_index = int(np.argmax(probabilities))
                predicted_class = CLASS_NAMES[predicted_index]
                confidence = float(probabilities[predicted_index]) * 100

                st.success(f"Prediksi: {predicted_class}")
                st.metric("Tingkat keyakinan model", f"{confidence:.2f}%")

                if confidence < 60:
                    st.warning(
                        "Keyakinan model relatif rendah. Hasil ini perlu diperiksa "
                        "kembali dan tidak boleh dianggap sebagai diagnosis pasti."
                    )
                elif confidence < 80:
                    st.info(
                        "Model memiliki keyakinan sedang. Sebaiknya bandingkan "
                        "dengan kondisi daun secara langsung."
                    )
                else:
                    st.info(
                        "Model cukup yakin terhadap hasil prediksi, tetapi hasil "
                        "tetap perlu dikonfirmasi secara visual."
                    )

            st.divider()
            st.subheader("Probabilitas setiap kelas")

            probability_table = pd.DataFrame({
                "Kelas": CLASS_NAMES,
                "Probabilitas (%)": probabilities * 100
            }).sort_values("Probabilitas (%)", ascending=False)

            chart_data = probability_table.set_index("Kelas")
            st.bar_chart(chart_data)

            st.dataframe(
                probability_table.style.format({"Probabilitas (%)": "{:.2f}%"}),
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Catatan: hasil klasifikasi bergantung pada kualitas gambar, "
                "kemiripan gambar dengan data pelatihan, dan kondisi model. "
                "Gunakan gambar daun yang jelas, tidak terlalu gelap, dan fokus."
            )

        except Exception as e:
            st.error("Gambar tidak dapat diproses.")
            st.code(str(e))

# =========================================================
# TENTANG MODEL
# =========================================================
elif page == "Tentang Model":
    st.title("Tentang Model")
    st.write(
        "Model yang digunakan adalah Convolutional Neural Network (CNN) "
        "dengan arsitektur MobileNetV2 melalui pendekatan *transfer learning*."
    )

    st.subheader("Ringkasan pelatihan")
    col1, col2, col3 = st.columns(3)
    col1.metric("Jumlah gambar", "4.000")
    col2.metric("Jumlah kelas", "8")
    col3.metric("Akurasi data test", "98,65%")

    st.subheader("Pembagian data")
    split_df = pd.DataFrame({
        "Subset": ["Training", "Validasi", "Testing"],
        "Jumlah gambar": [2800, 608, 592]
    })
    st.dataframe(split_df, use_container_width=True, hide_index=True)

    st.subheader("Kategori")
    for class_name in CLASS_NAMES:
        st.write(f"- {class_name}")

    st.caption(
        "Angka evaluasi ditampilkan berdasarkan laporan pelatihan model. "
        "Performa pada gambar baru dapat berbeda dari performa pada data test."
    )
