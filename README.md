# DAVI – Detecção de Anomalias em Vazão Inteligente

Deteccao de anomalias em dados telemetricos de vazao (ANA). Pacote Python: `hidroanomalias`.

Plataforma em Python para detectar anomalias em series de **vazao telemetrica** usando o metodo **LSTM** de

> Park, K.; Jung, Y.; Seong, Y.; Lee, S. (2022). *Development of Deep Learning Models to Improve the Accuracy of
> Water Levels Time Series Prediction through Multivariate Hydrological Data*. Water 14(3), 469.
> https://doi.org/10.3390/w14030469

O LSTM e' treinado com as **series hidroclimatologicas extraidas do GEE** (ERA5-Land, IMERG, GSMaP...) para prever
a vazao. O residuo da previsao vira **probabilidade de anomalia**, que e' combinada com a regra fisica
**vazao de jusante >= soma das montantes** e com regras simples (sensor travado, valor negativo). O resultado e'
um conjunto de **regioes anomalas** por estacao, exploradas num **app interativo** (Dash).

## Site da equipe (GitHub Pages)

As simulacoes ja' salvas (diaria e horaria) viram um site estatico publicado no GitHub Pages:
mapa das bacias, ficha climatica, serie observada x prevista com chuva e probabilidade, as 4 estacoes juntas,
tabela de eventos (clique -> abre o evento na serie), montante x jusante, desempenho e downloads (CSV/Excel).

- Gerado por `scripts/gerar_site.py`, que usa as MESMAS funcoes do app (ficha climatica, metricas,
  consistencia montante-jusante) e le a analise salva (`.pt` mais recente de `resultados_roraima/` e
  `resultados_roraima_h/`) com `scripts/ler_pt.py`, sem PyTorch. As abas espelham as do app: Mapa, Serie
  temporal, Todas as estacoes, Regioes anomalas, Chuva e vazao mensais, Montante x jusante, Desempenho do
  modelo e Info do metodo.
- Publicado por `.github/workflows/site.yml` a cada push na `main`.
- Ver localmente: `python scripts/gerar_site.py && python -m http.server -d _site 8000` -> http://localhost:8000

**Publicar pela 1a vez**
1. Crie o repositorio no GitHub (`DAVI`) e envie esta pasta:
   (o upload pelo site do GitHub nao aceita arquivos > 25 MB, como `simulacao_h.csv`; use git ou GitHub Desktop)
   ```bash
   git init -b main && git add -A && git commit -m "versao inicial"
   git remote add origin https://github.com/andradejmn/DAVI.git
   git push -u origin main
   ```
2. No repositorio: **Settings -> Pages -> Build and deployment -> Source: GitHub Actions**.
3. Aba **Actions** -> "Publicar site" -> *Run workflow* (ou faca qualquer push). Em ~1 min o site fica em
   `https://andradejmn.github.io/DAVI/`.

**Atualizar o site:** rode a analise de novo (app ou `rodar_diario.py` / `rodar_horario.py`); a analise salva
(`.pt`) vai para `resultados_roraima/` ou `resultados_roraima_h/` e o site usa a mais recente de cada pasta.
Exporte tambem pelo app o relatorio de eventos (Excel) com o mesmo nome (`eventos_anomalos_D.xlsx` /
`eventos_anomalos_h.xlsx`) e, se quiser o CSV para download, a simulacao (`simulacao_D.csv` / `simulacao_h.csv`).
Depois e' so' fazer push.

**Rodar a simulacao no proprio GitHub (sem instalar nada):** aba **Actions -> Rodar simulacao -> Run workflow**.
Escolha a escala (ambas, D ou h), o metodo (`lstm`, `mediana_mad` ou um metodo novo registrado em
`hidroanomalias/metodos`), o modo e, se quiser, parametros extras em JSON. O GitHub instala o PyTorch (CPU), treina,
detecta, grava `resultados_roraima*/` (analise `.pt`, `eventos_anomalos_*.xlsx`, `simulacao_*.csv`), faz o commit e
republica o site. Tempos na CPU do GitHub: diaria ~2-5 min, horaria rapida ~20-40 min; a horaria completa leva horas
(prefira o Colab com GPU). Os resultados tambem ficam 30 dias como artefato baixavel na pagina da execucao; com
`publicar` desmarcado nada e' gravado (bom para testar um metodo novo). O mesmo script roda local:
`python scripts/simular.py --escala D` (ou `--escala h`, `--metodo ...`, `--completo`, `--parametros '{...}'`).
O site mostra sempre a analise mais recente de cada escala (pela data gravada no `.pt`).

**Quem ve o site:** o GitHub Pages e' publico na internet (mesmo com repositorio privado, nos planos Pro/Team);
so' o GitHub Enterprise Cloud restringe o site aos membros da organizacao.

**App interativo completo (Dash) no navegador, sem instalar nada:** no GitHub, *Code -> Codespaces -> Create
codespace on main*. O ambiente instala as dependencias sozinho; depois rode `python rodar_diario.py`
(ou `rodar_horario.py`) e a porta 8050/8051 abre no navegador. Os dados ja' estao em `dados/01_hidroclimatico`
(`caminhos.txt` aponta para la').

## Conteudo

```
deteccao_anomalias/
  app.py                       inicia o app localmente
  config.yaml                  dados SINTETICOS de exemplo (dados_exemplo/)
  config_roraima.yaml          seus dados reais (01_hidroclimatico + bacias)
  requirements.txt
  notebooks/02_Deteccao_de_Anomalias_Dados_Telemetricos.ipynb   (Colab, le do Drive)
  hidroanomalias/
    dados.py         leitura/alinhamento (vazao, GEE, estacoes, bacias, indicadores de qualidade)
    metodos/         REGISTRO de metodos (LSTM Park 2022, Mediana+MAD; espaco para GSIM, Leigh, Ye, Santos)
    probabilidade.py residuo -> probabilidade (t de Student assimetrica), combinacao, regioes
    topologia.py     consistencia montante -> jusante
    pipeline.py      metodo + regra espacial + regras fisicas -> eventos; repontuar sem retreinar
    calibracao.py    calibracao SEM rotulos (injecao de anomalias sinteticas)
    clima.py         ficha climatica da bacia
    graficos.py      figuras plotly (usadas pelo app e pelo notebook)
    regional.py      balizamento pelas estacoes vizinhas
    relatorio.py     planilha Excel de eventos: justificativa + zoom das estacoes em cada evento
    app.py           app Dash
    exemplo.py       gera dados sinteticos com anomalias rotuladas (para validar o metodo)
  resultados_roraima/lstm_individual_D.pt   analise ja' treinada nos seus dados (diario)
  tests/             testes rapidos (pipeline e callbacks do app)
```

## Como usar no Colab

1. Descompacte esta pasta no Drive, p.ex. `MyDrive/CAMELS-Horario_Brasil/deteccao_anomalias`.
2. Abra `notebooks/02_Deteccao_de_Anomalias_Dados_Telemetricos.ipynb` no Colab (de preferencia com GPU).
3. Ajuste `PASTA_DADOS` (pasta `01_hidroclimatico`), `ARQ_BACIAS` (o `.shp` ou `.geojson`) e rode as celulas.
4. A ultima celula abre o app dentro do Colab (`jupyter_mode='external'` abre em outra aba).

## Escala diaria x horaria

| | Diaria (`config_roraima.yaml`) | Horaria (`config_roraima_horario.yaml`) |
|---|---|---|
| Passo | 1 dia (media da vazao, soma da chuva) | 1 hora (resolucao nativa) |
| Janela do LSTM | 14 dias (artigo) | 3 dias = 72 h |
| Ativacao / epocas | ReLU / 600 (artigo) | tanh (cuDNN) / 100 |
| Deteccao | regioes de >= 1 dia | suaviza 3 h, regiao >= 3 h, funde lacunas <= 6 h, confirmacao pelas vizinhas 0.99 |
| Resultados | `resultados_roraima/` | `resultados_roraima_h/` |
| Treino | ~1-2 min na CPU | GPU recomendada (Colab); na CPU, horas |

O app mostra a escala na barra lateral e so' abre analises salvas da MESMA escala.

```bash
python app.py --config config_roraima_horario.yaml --raiz "C:/.../01_hidroclimatico"
```

## Atalhos: um app para cada escala

1. Escreva em `caminhos.txt` a pasta dos dados (01_hidroclimatico), uma linha so'.
2. Em um terminal:  `python rodar_diario.py`   -> http://127.0.0.1:8050  (treina em ~1-2 min se preciso)
3. Em outro terminal: `python rodar_horario.py` -> http://127.0.0.1:8051 (usa a analise salva; se nao houver,
   treina a versao rapida para CPU, ~20-30 min)

Opcoes: `--treinar` (treina de novo), `--so-treinar` (treina e sai), `--completo` (horario com os parametros
completos do config, para GPU), `--raiz "C:/..."` (no lugar de caminhos.txt), `--porta 8060`.

## Como usar localmente

```bash
pip install -r requirements.txt
python app.py --config config_roraima.yaml --raiz /caminho/para/01_hidroclimatico
# ou, com os dados sinteticos:
python -m hidroanomalias.exemplo && python app.py
```

## O app

| Aba | O que mostra |
|---|---|
| Mapa | bacias coloridas pela % do tempo anomalo, sobre imagem de satelite / mapa claro / OSM, contorno do Brasil, botao "Brasil". **Clique numa bacia** -> ficha climatica (chuva, ETP, temperatura, umidade, vazao media, Q95, Q5, coeficiente de escoamento, aridez, regime mensal) |
| Todas as estacoes | as 4 vazoes no MESMO grafico (m3/s ou L/s/km2), com anomalias, esperado pelas vizinhas, previsto, chuva e evapo ligaveis; ou empilhadas |
| Serie temporal | chuva, vazao observada x prevista com faixa de tolerancia, regioes sombreadas, probabilidade (escala de surpresa: 0.9 / 0.99 / 0.999), indicadores de qualidade da ANA |
| Regioes anomalas | mapa de calor estacao x mes + tabela de regioes (clique -> abre na serie). A coluna `outras_estacoes_simultaneas` ajuda a separar evento hidrologico real (todas as estacoes juntas) de falha de sensor (uma so') |
| Chuva e vazao mensais | series mensais e climatologia |
| Montante x jusante | vazao de jusante x soma das montantes defasada, razao e violacoes |
| Desempenho | NSE, R2, RMSE, MAE, MRPE (metricas do artigo) por treino/validacao/teste; curvas de perda |
| Info do metodo | parametros, entradas da rede, correlacoes, calibracao dos residuos |

Exportacao: CSV das series, CSV das regioes e **relatorio Excel de eventos** (1 linha por evento com data, estacao,
conclusao e justificativa; aba Graficos com o zoom das 4 estacoes em cada evento; coluna para validacao do analista).

Barra lateral: estacoes, metodo, modo **individual** (1 rede por estacao) ou **grupo** (1 rede global),
parametros do modelo (exigem retreino) e de deteccao (aplicam sem retreinar), **calibracao automatica**,
analises salvas e exportacao CSV.

## Metodo em uma pagina

1. **Previsao (artigo):** LSTM 50 -> Dropout 0.25 -> LSTM 50 -> Dense 25 -> Dense 1, ReLU, Adam, MSE, janela de
   14 dias, ~75% treino / 25% teste, ate' 600 epocas (com parada antecipada). Entradas: a propria vazao
   (autorregressivo, como no artigo) + variaveis do GEE (`vazao_mm` e colunas de qualidade sao excluidas - seria
   vazamento do alvo). Selecao de variaveis por correlacao (criterio do artigo) e' opcional. GRU tambem disponivel.
2. **Residuo -> probabilidade:** r = log(1+Q_obs) - log(1+Q_prev). A escala e' estimada na validacao,
   **separada para residuos positivos e negativos e para periodos com/sem chuva recente** (a rede subestima subidas
   de cheia), com cauda t de Student (nu >= 3) e incerteza do MC-dropout. p = 1 - valor-p bilateral.
3. **Limpeza das entradas:** 2a passada em que a vazao suspeita usada como ENTRADA e' trocada pela prevista,
   para um pico nao contaminar as previsoes seguintes.
4. **Regra espacial:** p_espacial alto quando Q_jus < (1-tol) x soma Q_mont defasada (defasagem estimada por
   correlacao cruzada). A regra nao diz QUAL estacao errou - a violacao vai para todas as envolvidas.
5. **Balizamento pelas vizinhas** (`regional.py`): para cada estacao, uma regressao robusta (Huber, em log, com as
   defasagens) preve a vazao a partir das vizinhas mais correlacionadas. Serve para (a) **atribuir** a violacao
   montante>jusante so' a' estacao que se descolou do grupo e (b) no modo **confirmar** (padrao), manter um alarme
   do LSTM so' se a estacao tambem se descolar das vizinhas - se todas sobem/descem juntas, e' evento real.
   Nos dados sinteticos: precisao 0.61 -> 0.86, alarmes falsos 6.2 -> 1.5 por ano/estacao, mesmo recall por evento.
6. **Regras fisicas:** valor repetido por >= N dias (sensor travado - o LSTM autorregressivo nao ve' isso),
   vazao negativa (e zero, opcional).
7. **Combinacao:** p_final = 1 - (1-p_metodo)(1-w_esp p_esp)(1-w_reg p_reg)(1-w_viz p_viz); regioes = trechos com
   p >= limiar.

### Validacao nos dados sinteticos (anomalias injetadas conhecidas)

Modo individual, limiar 0.99, recall por evento: picos 95%, degraus 88%, zeros 100%, sensor travado 100%
(regra fisica), deriva lenta 12% (o LSTM autorregressivo acompanha a deriva; use `usar_vazao_passada = nao` ou
`horizonte` maior para essa classe), ~6 alarmes falsos por ano por estacao.

### Nos seus dados (diario, parametros do artigo)

NSE de teste 0.85-0.91 ("muito bom" na escala do artigo). Calibracao por injecao na estacao 14500000: F1 = 0.77,
recall por evento = 100% com os parametros padrao.

## Adicionar um metodo novo

Veja `hidroanomalias/metodos/base.py`: herde `MetodoBase`, declare os `Parametro`s (viram campos no app) e
implemente `ajustar()` e `pontuar()`; registre em `hidroanomalias/metodos/__init__.py`. O app, a calibracao e a
exportacao funcionam sem mudancas. `mediana_mad.py` e' o exemplo minimo.
