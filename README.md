# Detetor Distração Rodoviária - Inteligência Computacional 2026/27 (ISEC)

Trabalho prático da Meta III: classificação de imagens de condutores com transfer learning.

**Autores:** Leonardo Duarte e Afonso Frade

**Aplicação web:** [https://detetor-distracao-rodoviaria---inteligencia-computacional.streamlit.app](https://detetor-distracao-rodoviaria---inteligencia-computacional.streamlit.app)

## Modelo
- Base: MobileNetV2 pré-treinada no ImageNet (Keras Applications), com fine-tuning dos últimos blocos e data augmentation.
- Rede de topo otimizada com PSO, GWO e Random Search: Dense(109, ReLU) → Dropout(0,22) → Dense(10, softmax).
- Dataset: State Farm Distracted Driver Detection (Kaggle), 10 classes, divisão por condutor.
- Teste (4 condutores nunca vistos): accuracy de 75,9% (10 classes); F1 macro de 0,711 (7 categorias, juntando as 4 classes do telemóvel).
- Estado "Incerto": quando a confiança fica abaixo de 0,90 (limiar escolhido na validação).

## Ficheiros
- `app.py` — aplicação Streamlit
- `modelo_final.keras` — modelo treinado (inclui o pré-processamento)
- `classes.json` — nomes das classes, agrupamento em 7 categorias e limiar de incerteza
- `requirements.txt` — dependências com as versões fixadas
- `.streamlit/config.toml` — tema visual da aplicação
- `exemplos/` — uma imagem de teste por classe, escolhidas manualmente pela nitidez da ação, sem consultar as previsões do modelo

## Executar localmente
    pip install -r requirements.txt
    streamlit run app.py

## Limitações
O modelo foi treinado com imagens tiradas do lado do passageiro, com o condutor de perfil.
Imagens com outro ângulo, por exemplo de uma webcam de frente, não são fiáveis.
