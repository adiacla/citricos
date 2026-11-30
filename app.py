import os
import warnings

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------
# Configuración de la página
# ---------------------------------------------------------------
st.set_page_config(
    page_title="Detección de enfermedades en hojas de mango",
    page_icon="🥭",
    layout="centered",
    initial_sidebar_state="collapsed",
)

MODEL_PATH = "mango_model.h5"
BANNER_PATH = "hojas_citricos.jpg"
IMG_SIZE = (224, 224)

# Nombres originales del modelo (en inglés) y su traducción para mostrar
CLASS_NAMES = {
    0: "Anthracnose",
    1: "Bacterial Canker",
    2: "Cutting Weevil",
    3: "Die Back",
    4: "Gall Midge",
    5: "Healthy",
    6: "Powdery Mildew",
    7: "Sooty Mould",
}

DISPLAY_NAMES = {
    "Anthracnose": "Antracnosis",
    "Bacterial Canker": "Cancro bacteriano",
    "Cutting Weevil": "Gorgojo del corte",
    "Die Back": "Muerte descendente (Die Back)",
    "Gall Midge": "Mosca agallera (Gall Midge)",
    "Healthy": "Hoja sana",
    "Powdery Mildew": "Oídio (mildiu polvoso)",
    "Sooty Mould": "Fumagina",
}

REMEDIES = {
    "Anthracnose": "Retira hojas y ramas afectadas, evita el riego por aspersión y mejora la ventilación. Consulta un fungicida cúprico o protector, respetando la dosis de la etiqueta.",
    "Bacterial Canker": "Retira el tejido infectado con herramientas desinfectadas, evita heridas en la planta y no trabajes con plantas mojadas. Puedes aplicar productos a base de cobre según la etiqueta.",
    "Cutting Weevil": "Recoge y destruye el material caído y revisa las ramas tiernas con frecuencia. Usa trampas y control según las recomendaciones de tu región.",
    "Die Back": "Poda las ramas secas unos 10 a 15 cm por debajo del tejido afectado. Desinfecta las tijeras entre cortes y aplica un fungicida cúprico después de la poda.",
    "Gall Midge": "Retira las agallas y los brotes afectados. Monitorea los brotes tiernos, que son los más susceptibles, y controla según la recomendación local.",
    "Powdery Mildew": "Reduce la humedad y mejora la ventilación entre plantas. Puedes usar azufre o fungicidas específicos según la etiqueta del producto.",
    "Sooty Mould": "La fumagina crece sobre la melaza de insectos chupadores (mosca blanca, cochinillas). Controla esas plagas y limpia las hojas con agua jabonosa suave.",
}

# ---------------------------------------------------------------
# Estilos visuales
# ---------------------------------------------------------------
st.markdown(
    """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .block-container {padding-top: 2rem; max-width: 900px;}

    .hero {
        background: linear-gradient(135deg, #1b5e20 0%, #43a047 60%, #9ccc65 100%);
        border-radius: 18px;
        padding: 2rem 2rem 1.6rem 2rem;
        color: white;
        box-shadow: 0 8px 24px rgba(0,0,0,0.18);
        margin-bottom: 1.5rem;
    }
    .hero h1 {color: white; font-size: 2.1rem; margin: 0 0 .4rem 0;}
    .hero p {margin: 0; font-size: 1.05rem; opacity: .95;}

    .card {
        background: rgba(128,128,128,0.08);
        border: 1px solid rgba(128,128,128,0.22);
        border-radius: 14px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1rem;
    }
    .card h3 {margin-top: 0;}

    .step {
        display: flex; gap: .8rem; align-items: flex-start; margin-bottom: .6rem;
    }
    .step-num {
        background: #43a047; color: white; font-weight: 700;
        border-radius: 50%; min-width: 28px; height: 28px;
        display: flex; align-items: center; justify-content: center;
    }

    .result-badge {
        display: inline-block; padding: .45rem .9rem; border-radius: 999px;
        font-weight: 700; color: white; font-size: 1.05rem; margin-bottom: .6rem;
    }
    .badge-ok {background: #2e7d32;}
    .badge-warn {background: #e65100;}

    .footer {
        text-align: center; margin-top: 3rem; padding: 1.2rem;
        border-top: 1px solid rgba(128,128,128,0.3);
        opacity: .85; font-size: .95rem;
    }
    .footer strong {color: #43a047;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------
# Modelo (cacheado para no recargarlo en cada interacción)
# ---------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

# ---------------------------------------------------------------
# Encabezado
# ---------------------------------------------------------------
if os.path.exists(BANNER_PATH):
    st.image(BANNER_PATH, use_container_width=True)

st.markdown(
    """
    <div class="hero">
        <h1>🥭 Detección de enfermedades en hojas de mango</h1>
        <p>Sube una fotografía de una hoja y obtén un diagnóstico
        con recomendaciones básicas de manejo.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------
# Instrucciones de uso
# ---------------------------------------------------------------
with st.expander("📖 Instrucciones de uso", expanded=True):
    steps = [
        "Toma una foto clara de una hoja, con buena luz y sin sombras fuertes.",
        "Procura que la hoja ocupe la mayor parte de la imagen.",
        "Sube el archivo en formato JPG o PNG usando el botón de abajo.",
        "Revisa el diagnóstico, el nivel de confianza y la sugerencia de manejo.",
    ]
    for i, s in enumerate(steps, 1):
        st.markdown(
            f'<div class="step"><div class="step-num">{i}</div><div>{s}</div></div>',
            unsafe_allow_html=True,
        )
    st.caption(
        "⚠️ Esta herramienta es orientativa. Para decisiones de manejo, "
        "consulta a un ingeniero agrónomo o a tu asistencia técnica."
    )

# ---------------------------------------------------------------
# Carga de la imagen
# ---------------------------------------------------------------
file = st.file_uploader(
    "Sube la imagen de la hoja",
    type=["jpg", "jpeg", "png"],
    help="Formatos aceptados: JPG y PNG",
)

if file is None:
    st.info("👆 Sube una imagen para comenzar el análisis.")
else:
    with st.spinner("Analizando la hoja..."):
        model = load_model()
        image = Image.open(file)
        img = ImageOps.fit(image.convert("RGB"), IMG_SIZE, Image.Resampling.LANCZOS)
        arr = np.asarray(img)[np.newaxis, ...]
        probs = model.predict(arr, verbose=0)[0]

    idx = int(np.argmax(probs))
    class_key = CLASS_NAMES[idx]
    class_es = DISPLAY_NAMES[class_key]
    confidence = float(probs[idx]) * 100

    col_img, col_res = st.columns([1, 1], gap="large")

    with col_img:
        st.image(image, caption="Imagen cargada", use_container_width=True)

    with col_res:
        is_healthy = class_key == "Healthy"
        badge_class = "badge-ok" if is_healthy else "badge-warn"
        st.markdown(
            f'<div class="result-badge {badge_class}">{class_es}</div>',
            unsafe_allow_html=True,
        )
        st.metric("Nivel de confianza", f"{confidence:.1f} %")

        st.markdown("**Otras probabilidades**")
        top = np.argsort(probs)[::-1][:3]
        for i in top:
            name = DISPLAY_NAMES[CLASS_NAMES[int(i)]]
            st.progress(float(probs[i]), text=f"{name}: {probs[i]*100:.1f} %")

    if is_healthy:
        st.balloons()
        st.success("🌿 ¡Buenas noticias! La hoja parece sana.")
    else:
        st.markdown(
            f'<div class="card"><h3>🩺 Recomendación para {class_es}</h3>'
            f'<p>{REMEDIES[class_key]}</p></div>',
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------
# Pie de página
# ---------------------------------------------------------------
st.markdown(
    """
    <div class="footer">
        Desarrollado por <strong>Alfredo Díaz</strong><br>
        <strong>Smart Regions Center</strong> · UNAB
    </div>
    """,
    unsafe_allow_html=True,
)

