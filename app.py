import os
import json
import glob
import numpy as np
import streamlit as st
import tensorflow as tf
import keras
from PIL import Image

st.set_page_config(page_title="Deteção de condutor distraído", page_icon="🚗", layout="wide")


# 1) Modelo e mapeamento das classes (carregados uma só vez)
@st.cache_resource
def carregar_modelo():
    return keras.models.load_model("modelo_final.keras")

@st.cache_data
def carregar_info():
    with open("classes.json", encoding="utf-8") as f:
        return json.load(f)

modelo = carregar_modelo()
INFO = carregar_info()
NOMES_10 = INFO["nomes_10"]
NOMES_7 = INFO["nomes_7"]
MAPA_7 = np.array(INFO["mapa_7"])
TAM = INFO["tamanho_imagem"]
LIMIAR = INFO.get("limiar_incerteza", 0.0)       # escolhido na validação (célula 15)


# 2) Pré-processamento (igual ao do treino) e classificação
def preparar(imagem):
    """Imagem PIL/numpy -> tensor 1x224x224x3 com valores 0-255."""
    imagem = np.asarray(imagem)
    if imagem.ndim == 2:                          # tons de cinzento -> RGB
        imagem = np.stack([imagem] * 3, axis=-1)
    imagem = imagem[..., :3]                      # remove o canal alfa (PNG)
    x = tf.image.resize(tf.cast(imagem, tf.float32), (TAM, TAM), antialias=True)
    return x[None]

def classificar(imagem):
    prob10 = modelo.predict_on_batch(preparar(imagem))[0]
    prob7 = np.zeros(len(NOMES_7))
    np.add.at(prob7, MAPA_7, prob10)              # soma as 4 classes do telemóvel
    c10 = int(np.argmax(prob10))
    c7 = int(MAPA_7[c10])                         # mesma regra das métricas do relatório
    return prob10, prob7, c10, c7, float(prob7[c7])


# 3) Interface
st.title("🚗 Deteção de condutor distraído")
st.markdown(
    "Inteligência Computacional 2026/27 (ISEC) — Leonardo Duarte e Afonso Frade. "
    "Modelo: MobileNetV2 pré-treinada no ImageNet, com fine-tuning no dataset "
    "State Farm Distracted Driver Detection (10 classes)."
)
st.info("O modelo foi treinado com imagens tiradas do lado do passageiro, com o condutor de perfil. "
        "Fotografias de frente (por exemplo, da webcam de um portátil) estão fora desse contexto "
        "e o resultado não é fiável.")

esquerda, direita = st.columns(2)

with esquerda:
    origem = st.radio("Origem da imagem", ["Carregar ficheiro", "Câmara", "Exemplo"], horizontal=True)
    imagem = None
    if origem == "Carregar ficheiro":
        ficheiro = st.file_uploader("Imagem (JPG ou PNG)", type=["jpg", "jpeg", "png"])
        if ficheiro is not None:
            imagem = Image.open(ficheiro).convert("RGB")
    elif origem == "Câmara":
        foto = st.camera_input("Tirar fotografia")
        if foto is not None:
            imagem = Image.open(foto).convert("RGB")
    else:
        exemplos = sorted(glob.glob(os.path.join("exemplos", "*.jpg")))
        escolhido = st.selectbox("Exemplo (teste_cX = classe real; novo_X = sem etiqueta)",
                                 exemplos, format_func=os.path.basename)
        imagem = Image.open(escolhido).convert("RGB")

    if imagem is not None:
        st.image(imagem, caption="Imagem submetida")

with direita:
    if imagem is None:
        st.write("Carregue uma imagem, tire uma fotografia ou escolha um exemplo.")
    else:
        prob10, prob7, c10, c7, confianca = classificar(imagem)

        if confianca < LIMIAR:
            st.warning(f"❓ **Incerto** — a confiança ({confianca:.0%}) está abaixo do limiar "
                       f"({LIMIAR:.0%}). Melhor palpite: **{NOMES_7[c7]}**")
        elif c7 == 0:
            st.success(f"✅ **Condução normal** ({confianca:.0%})")
        else:
            st.error(f"⚠️ **Condutor distraído: {NOMES_7[c7]}** ({confianca:.0%})")
        st.write(f"Classe mais provável (10 classes): **{NOMES_10[c10]}** ({prob10[c10]:.0%})")

        st.subheader("Probabilidades (7 categorias)")
        for i in np.argsort(prob7)[::-1]:
            st.progress(float(prob7[i]), text=f"{NOMES_7[i]}: {prob7[i]:.1%}")

        with st.expander("Probabilidades das 10 classes"):
            for i in np.argsort(prob10)[::-1]:
                st.progress(float(prob10[i]), text=f"{NOMES_10[i]}: {prob10[i]:.1%}")