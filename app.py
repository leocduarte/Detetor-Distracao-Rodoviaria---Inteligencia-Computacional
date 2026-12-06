import os
import re
import json
import glob
import html
import hashlib
import numpy as np
import streamlit as st
import tensorflow as tf
import keras
from PIL import Image

st.set_page_config(page_title="Detetor de Distração ao Volante", page_icon="🚗",
                   layout="wide", initial_sidebar_state="auto")

# ---------------------------------------------------------------- estilo
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea { font-family: 'Inter', sans-serif; }
#MainMenu, footer {visibility: hidden;}
[data-testid="stHeaderActionElements"], .hero h1 a {display: none !important;}
[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {padding: 28px 32px; border-radius: 20px; margin-bottom: 24px;
  background: linear-gradient(135deg, rgba(124,92,255,.28), rgba(34,211,238,.10));
  border: 1px solid rgba(255,255,255,.08);}
.hero h1 {font-size: 2.3rem; font-weight: 800; margin: 0 0 6px 0; line-height: 1.15;
  background: linear-gradient(90deg, #ffffff, #c4b5fd); -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;}
.hero p {color: #aab0c0; margin: 0 0 14px 0; font-size: 1.02rem;}
.chip {display: inline-block; padding: 6px 12px; margin: 4px 6px 0 0; border-radius: 999px;
  background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.09);
  font-size: .85rem; color: #d7dbe6;}
.passo {font-size: .78rem; letter-spacing: .09em; text-transform: uppercase; color: #8b93a7;
  font-weight: 700; margin-bottom: 8px;}
.resultado {display: flex; align-items: center; gap: 22px; padding: 22px; border-radius: 18px; margin-bottom: 14px;}
.anel {width: 100px; height: 100px; border-radius: 50%; display: flex; align-items: center;
  justify-content: center; flex-shrink: 0;}
.anel span {width: 78px; height: 78px; border-radius: 50%; background: #0B0F19; display: flex;
  align-items: center; justify-content: center; font-weight: 800; font-size: 1.3rem;}
.estado {font-size: 1.5rem; font-weight: 800; margin: 0;}
.detalhe {color: #aab0c0; margin: 6px 0 0 0; font-size: .95rem;}
.barra {margin: 12px 0;}
.barra-topo {display: flex; justify-content: space-between; font-size: .9rem; margin-bottom: 5px;}
.barra-fundo {height: 10px; border-radius: 999px; background: rgba(255,255,255,.07); overflow: hidden;}
.barra-cheia {height: 100%; border-radius: 999px;}
.vazio {text-align: center; padding: 70px 20px; color: #8b93a7; border: 1px dashed rgba(255,255,255,.14);
  border-radius: 18px; font-size: 1.05rem;}
.verif {padding: 10px 14px; border-radius: 12px; background: rgba(255,255,255,.04); margin-bottom: 8px; font-size: .92rem;}
.hist {display: grid; grid-template-columns: 14px 1fr auto 52px; gap: 12px; align-items: center;
  padding: 9px 4px; border-bottom: 1px solid rgba(255,255,255,.06); font-size: .9rem;}
.ponto {width: 10px; height: 10px; border-radius: 50%;}
.stButton > button {border-radius: 10px; font-weight: 600;}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- modelo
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
LIMIAR = INFO.get("limiar_incerteza", 0.0)
CORES = {"normal": "#22C55E", "distraido": "#EF4444", "incerto": "#F59E0B"}


def preparar(imagem):
    """Imagem PIL -> tensor 1x224x224x3 com valores 0-255 (igual ao treino)."""
    imagem = np.asarray(imagem)
    if imagem.ndim == 2:
        imagem = np.stack([imagem] * 3, axis=-1)
    imagem = imagem[..., :3]
    x = tf.image.resize(tf.cast(imagem, tf.float32), (TAM, TAM), antialias=True)
    return x[None]

def classificar(imagem):
    prob10 = modelo.predict_on_batch(preparar(imagem))[0]
    prob7 = np.zeros(len(NOMES_7))
    np.add.at(prob7, MAPA_7, prob10)
    c10 = int(np.argmax(prob10))
    c7 = int(MAPA_7[c10])                         # mesma regra das métricas do relatório
    return prob10, prob7, c10, c7, float(prob7[c7])

def classe_do_ficheiro(caminho):
    """teste_c2_p024.jpg -> 2 (None para imagens sem etiqueta)."""
    m = re.search(r"_c(\d)_", os.path.basename(caminho))
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------- componentes HTML
def html_resultado(estado, titulo, detalhe, confianca):
    cor = CORES[estado]
    return (f'<div class="resultado" style="background:{cor}1A;border:1px solid {cor}55">'
            f'<div class="anel" style="background:conic-gradient({cor} {confianca * 360:.0f}deg, '
            f'rgba(255,255,255,.08) 0)"><span>{confianca:.0%}</span></div>'
            f'<div><p class="estado" style="color:{cor}">{titulo}</p>'
            f'<p class="detalhe">{detalhe}</p></div></div>')

def html_barras(nomes, probs, destaque, cor):
    linhas = []
    for i in np.argsort(probs)[::-1]:
        c = cor if i == destaque else "#5B6478"
        linhas.append(f'<div class="barra"><div class="barra-topo"><span>{nomes[i]}</span>'
                      f'<span>{probs[i]:.1%}</span></div><div class="barra-fundo">'
                      f'<div class="barra-cheia" style="width:{probs[i] * 100:.1f}%;background:{c}">'
                      f'</div></div></div>')
    return "".join(linhas)


# ---------------------------------------------------------------- barra lateral
with st.sidebar:
    st.markdown("### 🎓 Sobre o projeto")
    st.write("Inteligência Computacional 2026/27 - ISEC")
    st.write("Leonardo Duarte · Afonso Frade")
    st.markdown("### ⚙️ Como funciona")
    st.write("1. A imagem é redimensionada para 224×224.")
    st.write("2. Uma MobileNetV2 (pré-treinada no ImageNet e afinada no dataset State Farm) "
             "calcula a probabilidade de cada uma das 10 classes.")
    st.write("3. As 4 classes do telemóvel juntam-se numa só categoria (7 categorias).")
    st.markdown("### ❓ Estado *Incerto*")
    st.write(f"Se a confiança na categoria escolhida ficar abaixo de {LIMIAR:.0%}, a app não "
             "dá uma resposta firme.")
    st.markdown("[📂 Código no GitHub](https://github.com/leocduarte/Detetor-Distracao-Rodoviaria---Inteligencia-Computacional)")


# ---------------------------------------------------------------- cabeçalho
st.markdown(
    '<div class="hero"><h1>Detetor de Distração ao Volante</h1>'
    '<p>Carrega uma imagem do condutor e o modelo diz se ele está concentrado na estrada '
    'ou distraído - e com que confiança.</p>'
    '<span class="chip">🧠 MobileNetV2 + fine-tuning</span>'
    '<span class="chip">⚡ ~30 ms por imagem</span>'
    '<span class="chip">🏷️ 10 classes · 7 categorias</span></div>',
    unsafe_allow_html=True)


# ---------------------------------------------------------------- passo 1: imagem
esquerda, direita = st.columns([1.05, 1], gap="large")
imagem, nome_img, classe_real = None, None, None

with esquerda:
    with st.container(border=True):
        st.markdown('<div class="passo">Passo 1 · Escolhe a imagem</div>', unsafe_allow_html=True)
        origem = st.segmented_control("Origem", ["🖼️ Exemplos", "📁 Carregar", "📷 Câmara"],
                                      default="🖼️ Exemplos", label_visibility="collapsed")

        if origem == "📁 Carregar":
            ficheiro = st.file_uploader("Imagem", type=["jpg", "jpeg", "png"],
                                        label_visibility="collapsed")
            if ficheiro is not None:
                imagem, nome_img = Image.open(ficheiro).convert("RGB"), ficheiro.name
        elif origem == "📷 Câmara":
            foto = st.camera_input("Fotografia", label_visibility="collapsed")
            if foto is not None:
                imagem, nome_img = Image.open(foto).convert("RGB"), "Fotografia da câmara"
        else:
            exemplos = sorted(glob.glob(os.path.join("exemplos", "*.jpg")))
            if st.session_state.get("exemplo") not in exemplos:
                st.session_state.exemplo = exemplos[0]
            for inicio in range(0, len(exemplos), 5):
                colunas = st.columns(5)
                for coluna, caminho in zip(colunas, exemplos[inicio:inicio + 5]):
                    with coluna:
                        st.image(caminho, use_container_width=True)
                        c = classe_do_ficheiro(caminho)
                        rotulo = NOMES_10[c] if c is not None else "Sem etiqueta"
                        ativo = caminho == st.session_state.exemplo
                        if st.button(rotulo, key=caminho, use_container_width=True,
                                     type="primary" if ativo else "secondary"):
                            st.session_state.exemplo = caminho
                            st.rerun()
            caminho = st.session_state.exemplo
            imagem = Image.open(caminho).convert("RGB")
            nome_img, classe_real = os.path.basename(caminho), classe_do_ficheiro(caminho)

        st.caption("ℹ️ O modelo foi treinado com a câmara do lado do passageiro (condutor de perfil). "
                   "Fotografias de frente, como as da webcam de um portátil, não são fiáveis.")

    if imagem is not None:
        with st.container(border=True):
            st.markdown('<div class="passo">Imagem submetida</div>', unsafe_allow_html=True)
            st.image(imagem, use_container_width=True)


# ---------------------------------------------------------------- passo 2: resultado
with direita:
    with st.container(border=True):
        st.markdown('<div class="passo">Passo 2 · Resultado</div>', unsafe_allow_html=True)
        if imagem is None:
            st.markdown('<div class="vazio">⬅️ Carrega uma imagem, tira uma fotografia '
                        'ou escolhe um exemplo.</div>', unsafe_allow_html=True)
        else:
            prob10, prob7, c10, c7, confianca = classificar(imagem)
            if confianca < LIMIAR:
                estado, titulo = "incerto", "❓ Incerto"
                detalhe = f"Confiança abaixo de {LIMIAR:.0%}. Melhor palpite: <b>{NOMES_7[c7]}</b>"
            elif c7 == 0:
                estado, titulo = "normal", "✅ Condução normal"
                detalhe = "O condutor parece concentrado na estrada."
            else:
                estado, titulo = "distraido", f"⚠️ Distraído: {NOMES_7[c7]}"
                detalhe = f"Classe mais provável: <b>{NOMES_10[c10]}</b> ({prob10[c10]:.0%})"
            st.markdown(html_resultado(estado, titulo, detalhe, confianca), unsafe_allow_html=True)

            if classe_real is not None:
                certo = int(MAPA_7[classe_real]) == c7
                st.markdown(f'<div class="verif">Classe real deste exemplo: <b>{NOMES_10[classe_real]}</b>'
                            f' — {"✅ categoria certa" if certo else "❌ categoria errada"}</div>',
                            unsafe_allow_html=True)

            separador7, separador10 = st.tabs(["7 categorias", "10 classes"])
            with separador7:
                st.markdown(html_barras(NOMES_7, prob7, c7, CORES[estado]), unsafe_allow_html=True)
            with separador10:
                st.markdown(html_barras(NOMES_10, prob10, c10, CORES[estado]), unsafe_allow_html=True)

            # Histórico da sessão (sem repetir a mesma imagem)
            ident = hashlib.md5(np.asarray(imagem).tobytes()).hexdigest()
            historico = st.session_state.setdefault("historico", [])
            if not historico or historico[0]["id"] != ident:
                historico.insert(0, {"id": ident, "nome": nome_img, "estado": estado,
                                     "titulo": titulo, "conf": confianca})
                del historico[6:]


# ---------------------------------------------------------------- histórico
if st.session_state.get("historico"):
    with st.container(border=True):
        st.markdown('<div class="passo">Histórico desta sessão</div>', unsafe_allow_html=True)
        linhas = "".join(
            f'<div class="hist"><span class="ponto" style="background:{CORES[h["estado"]]}"></span>'
            f'<span>{html.escape(h["nome"])}</span><span>{h["titulo"]}</span>'
            f'<span>{h["conf"]:.0%}</span></div>'
            for h in st.session_state.historico)
        st.markdown(linhas, unsafe_allow_html=True)