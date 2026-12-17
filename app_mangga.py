import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Konfigurasi halaman
st.set_page_config(
    page_title="Klasifikasi Daun Mangga",
    page_icon="🌿",
    layout="wide"
)

# Kelas mengikuti urutan output model saat pelatihan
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

IMAGE_SIZE = (160, 160)
MODEL_PATH = "model_mangga.keras"



@st.cache_resource
def load_trained_model():
    """Memuat model Keras satu kali selama aplikasi berjalan."""
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def prepare_image(image: Image.Image) -> np.ndarray:
    """Mengubah gambar ke ukuran dan skala yang digunakan saat pelatihan."""
    image = image.convert("RGB").resize(IMAGE_SIZE)
    image_array = np.asarray(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)
    # MobileNetV2 preprocessing: skala piksel menjadi rentang -1 sampai 1
    return preprocess_input(image_array)


# CSS sederhana
st.markdown("""
<style>
    .main {background-color: #f7faf7;}
    .hero {
        padding: 24px;
        border-radius: 16px;
        background: linear-gradient(120deg, #143d32, #39785b);
        color: white;
        margin-bottom: 20px;
    }
    .hero h1 {color: white; margin-bottom: 6px;}
    .hero p {color: #e4f1e8; margin-bottom: 0;}
    .result {
        padding: 18px;
        border-radius: 14px;
        background: #eaf5ed;
        border: 1px solid #c8e3d0;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>🌿 Klasifikasi Daun Mangga</h1>
    <p>Identifikasi kondisi daun mangga menggunakan model Deep Learning berbasis MobileNetV2.</p>
</div>
""", unsafe_allow_html=True)

# Navigasi
page = st.sidebar.radio(
    "Navigasi",
    ["Beranda", "Klasifikasi", "Tentang Model"]
)

if page == "Beranda":
    st.subheader("Selamat Datang")
    st.write(
        "Website ini digunakan untuk mengklasifikasikan citra daun mangga "
        "ke dalam delapan kategori berdasarkan model yang telah dilatih."
    )

    st.subheader("Kategori Klasifikasi")
    cols = st.columns(4)
    for i, class_name in enumerate(CLASS_NAMES):
        with cols[i % 4]:
            st.info(class_name)

    st.markdown("---")
    st.write(
        "Pilih menu **Klasifikasi** pada sidebar, kemudian unggah foto daun "
        "mangga untuk melihat hasil prediksi model."
    )

elif page == "Klasifikasi":
    st.subheader("Unggah Gambar Daun Mangga")
    uploaded_file = st.file_uploader(
        "Pilih gambar daun (JPG, JPEG, atau PNG)",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)

        left, right = st.columns([1, 1])
        with left:
            st.image(image, caption="Gambar yang diunggah", use_container_width=True)

        with st.spinner("Model sedang menganalisis gambar..."):
            try:
                model = load_trained_model()
                processed_image = prepare_image(image)
                predictions = model.predict(processed_image, verbose=0)
                probabilities = np.asarray(predictions)[0]

                if probabilities.ndim != 1 or len(probabilities) != len(CLASS_NAMES):
                    st.error(
                        "Jumlah output model tidak sesuai dengan 8 kelas. "
                        "Periksa kembali urutan dan jumlah kelas saat pelatihan."
                    )
                    st.stop()

                predicted_index = int(np.argmax(probabilities))
                predicted_class = CLASS_NAMES[predicted_index]
                confidence = float(probabilities[predicted_index]) * 100

                with right:
                    st.markdown("### Hasil Prediksi")
                    st.markdown(
                        f'<div class="result"><h2>{predicted_class}</h2>'
                        f'<p>Keyakinan model: <b>{confidence:.2f}%</b></p></div>',
                        unsafe_allow_html=True
                    )
                    st.progress(min(max(confidence / 100, 0.0), 1.0))

                    if predicted_class == "Healthy":
                        st.success("Model mengidentifikasi daun sebagai kategori Healthy.")
                    else:
                        st.warning(f"Model mengidentifikasi kategori: {predicted_class}.")

                st.markdown("---")
                st.subheader("Probabilitas Setiap Kelas")

                result_df = pd.DataFrame({
                    "Kelas": CLASS_NAMES,
                    "Probabilitas (%)": probabilities * 100
                }).sort_values("Probabilitas (%)", ascending=False)

                st.bar_chart(
                    result_df.set_index("Kelas"),
                    y="Probabilitas (%)"
                )
                st.dataframe(
                    result_df.style.format({"Probabilitas (%)": "{:.2f}%"}),
                    use_container_width=True,
                    hide_index=True
                )

            except FileNotFoundError:
                st.error(
                    "File model tidak ditemukan. Pastikan file model_mangga.keras "
                    "berada pada lokasi yang tercantum di dalam kode."
                )
            except Exception as error:
                st.error(f"Terjadi kesalahan saat memproses gambar: {error}")

else:
    st.subheader("Tentang Model")
    st.write(
        "Model klasifikasi menggunakan pendekatan transfer learning "
        "dengan arsitektur MobileNetV2 yang telah dilatih untuk mengenali "
        "delapan kategori kondisi daun mangga."
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Ukuran input", "160 × 160")
    col2.metric("Jumlah kelas", "8")
    col3.metric("Arsitektur", "MobileNetV2")

    st.markdown("#### Kelas yang dikenali")
    for class_name in CLASS_NAMES:
        st.write(f"- {class_name}")

    st.caption(
        "Pra-pemrosesan gambar menggunakan preprocess_input MobileNetV2, "
        "yang mengubah skala piksel ke rentang -1 hingga 1."
    )

st.markdown("---")
st.caption("Klasifikasi Daun Mangga | Aplikasi penelitian berbasis Streamlit")
