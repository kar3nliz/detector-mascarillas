import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

st.set_page_config(page_title="Detector de Mascarillas", page_icon="😷")
st.title("Detector de Mascarillas (Modelo TFLite)")
st.write("Sube una imagen para ejecutar la inferencia real del modelo.")

# ---------- Cargar modelo (una sola vez) ----------
@st.cache_resource
def cargar_modelo():
    interpreter = tf.lite.Interpreter(model_path="modelo_mascarillas.tflite")
    interpreter.allocate_tensors()
    return interpreter

interpreter = cargar_modelo()
entrada = interpreter.get_input_details()[0]
salida = interpreter.get_output_details()[0]
_, alto, ancho, _ = entrada["shape"]          # tamaño que espera el modelo (128x128)

# ---------- Preprocesar ----------
def preparar(imagen):
    imagen = ImageOps.exif_transpose(imagen)   # corrige fotos de celular rotadas
    imagen = imagen.convert("RGB").resize((ancho, alto))
    arr = np.array(imagen, dtype=np.float32)   # valores 0-255, SIN dividir entre 255
    return np.expand_dims(arr, axis=0)         # forma (1, alto, ancho, 3)

# ---------- Predecir ----------
def predecir(imagen):
    interpreter.set_tensor(entrada["index"], preparar(imagen))
    interpreter.invoke()
    return float(interpreter.get_tensor(salida["index"])[0][0])   # número entre 0 y 1

# ---------- Interfaz ----------
archivo = st.file_uploader("Sube una foto", type=["jpg", "jpeg", "png"])
foto = st.camera_input("...o toma una con la cámara")
fuente = archivo or foto

if fuente is not None:
    imagen = Image.open(fuente)
    st.image(imagen, caption="Imagen subida", use_container_width=True)

    p_sin = predecir(imagen)       # probabilidad de "sin mascarilla" (clase 1)
    p_con = 1 - p_sin              # probabilidad de "con mascarilla" (clase 0)

    st.subheader("Resultados de la predicción:")
    if p_con >= 0.5:
        st.success(f"😷 Con mascarilla ({p_con:.1%})")
    else:
        st.error(f"🙂 Sin mascarilla ({p_sin:.1%})")

    st.progress(p_con, text=f"Con mascarilla: {p_con:.1%}")
    st.progress(p_sin, text=f"Sin mascarilla: {p_sin:.1%}")
