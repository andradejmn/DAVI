"""
Metodo LSTM -- adaptacao para deteccao de anomalias de

  Park, K.; Jung, Y.; Seong, Y.; Lee, S. (2022). Development of Deep Learning
  Models to Improve the Accuracy of Water Levels Time Series Prediction through
  Multivariate Hydrological Data. Water 14(3), 469. doi:10.3390/w14030469

O que vem do artigo (Tabela 6 e Secao 2):
  * rede recorrente LSTM (ou GRU) empilhada: camada recorrente de entrada (50)
    -> Dropout(0.25) -> camada recorrente oculta (50) -> Dense(25) -> Dense(1);
  * ativacao ReLU; otimizador Adam; perda MSE; ate' 600 epocas;
  * janela de entrada de 14 dias; previsao do passo seguinte;
  * entrada MULTIVARIADA: a propria serie-alvo + variaveis hidrometeorologicas
    escolhidas pela correlacao com o alvo (no artigo: vazao, pressao de vapor,
    ponto de orvalho; a chuva diaria foi descartada por baixa correlacao);
  * divisao cronologica ~75% treino / 25% previsao; metricas MAE, RMSE, R2,
    NSE e MRPE.

O que foi acrescentado para virar DETECTOR de anomalias (o artigo so' preve):
  * alvo = vazao telemetrica (log1p + MinMax); covariaveis = series do GEE;
  * residuo r = log1p(Q_obs) - log1p(Q_prev); escala sigma = desvio robusto (MAD)
    dos residuos na validacao, combinado com a incerteza do MC-dropout
    (dropout ligado na inferencia, N amostras);
  * p_anomalia = 2*Phi(|r|/sigma) - 1;
  * "limpeza das entradas": uma 2a passada em que a vazao observada usada como
    ENTRADA e' trocada pela prevista nos pontos ja' suspeitos -- evita que um
    pico contamine as previsoes seguintes e que um sensor travado "ensine" a
    rede a prever o valor travado (persistencia);
  * modo GRUPO: um unico modelo global treinado com todas as estacoes (cada uma
    normalizada pela sua escala), com area da bacia e vazao de montante como
    entradas opcionais.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from ..probabilidade import ajustar_meia_t, prob_de_t
from .base import EstadoAjuste, MetodoBase, Parametro

try:
    import torch
    from torch import nn
except ImportError:  # o resto do pacote funciona sem torch
    torch = None
    nn = None


# =============================================================================
# Rede neural
# =============================================================================
if nn is not None:
    class CamadaRecorrente(nn.Module):
        """LSTM/GRU com ativacao configuravel (como o argumento `activation` do
        Keras). Com 'tanh' usa a implementacao nativa (cuDNN, rapida); com 'relu'
        (a do artigo) usa uma celula explicita."""

        def __init__(self, n_entrada, unidades, celula="LSTM", ativacao="relu"):
            super().__init__()
            self.celula, self.ativacao, self.unidades = celula.upper(), ativacao, unidades
            if ativacao == "tanh":
                classe = nn.LSTM if self.celula == "LSTM" else nn.GRU
                self.nativa = classe(n_entrada, unidades, batch_first=True)
            else:
                k = 4 if self.celula == "LSTM" else 3
                self.W = nn.Linear(n_entrada, k * unidades)
                self.U = nn.Linear(unidades, k * unidades, bias=self.celula == "GRU")
                nn.init.xavier_uniform_(self.W.weight)
                for i in range(k):
                    nn.init.orthogonal_(self.U.weight[i * unidades:(i + 1) * unidades])
                if self.celula == "LSTM":  # unit_forget_bias do Keras
                    with torch.no_grad():
                        self.W.bias.zero_()
                        self.W.bias[unidades:2 * unidades] = 1.0

        def forward(self, x):  # x: (lote, passos, n_entrada) -> (lote, passos, unidades)
            if self.ativacao == "tanh":
                return self.nativa(x)[0]
            act = torch.relu
            b, T, _ = x.shape
            h = x.new_zeros(b, self.unidades)
            c = x.new_zeros(b, self.unidades)
            wx = self.W(x)
            saidas = []
            u = self.unidades
            for t in range(T):
                if self.celula == "LSTM":
                    g = wx[:, t] + self.U(h)
                    i, f, gg, o = g[:, :u], g[:, u:2 * u], g[:, 2 * u:3 * u], g[:, 3 * u:]
                    c = torch.sigmoid(f) * c + torch.sigmoid(i) * act(gg)
                    h = torch.sigmoid(o) * act(c)
                else:  # GRU (reset_after=True, padrao Keras)
                    gx, gh = wx[:, t], self.U(h)
                    z = torch.sigmoid(gx[:, :u] + gh[:, :u])
                    r = torch.sigmoid(gx[:, u:2 * u] + gh[:, u:2 * u])
                    hh = act(gx[:, 2 * u:] + r * gh[:, 2 * u:])
                    h = z * h + (1 - z) * hh
                saidas.append(h)
            return torch.stack(saidas, 1)

    class RedePark2022(nn.Module):
        def __init__(self, n_entrada, celula="LSTM", ativacao="relu", unidades=50, n_camadas=2,
                     dropout=0.25, unidades_densa=25):
            super().__init__()
            camadas, n = [], n_entrada
            for _ in range(n_camadas):
                camadas.append(CamadaRecorrente(n, unidades, celula, ativacao))
                n = unidades
            self.recorrentes = nn.ModuleList(camadas)
            self.dropout = nn.Dropout(dropout)
            self.densa1 = nn.Linear(unidades, unidades_densa)
            self.saida = nn.Linear(unidades_densa, 1)

        def forward(self, x):
            for k, camada in enumerate(self.recorrentes):
                x = camada(x)
                if k < len(self.recorrentes) - 1:  # dropout entre as camadas recorrentes
                    x = self.dropout(x)
            return self.saida(torch.relu(self.densa1(x[:, -1]))).squeeze(-1)


# =============================================================================
# Preparacao das janelas
# =============================================================================
def _janelas(F: np.ndarray, L: int):
    """F (T, n) -> X (T, L, n) onde X[t] = F[t-L+1 .. t]; linhas com t < L-1 ficam NaN."""
    T, n = F.shape
    X = np.full((T, L, n), np.nan, dtype=np.float32)
    if T >= L:
        v = np.lib.stride_tricks.sliding_window_view(F, L, axis=0)  # (T-L+1, n, L)
        X[L - 1:] = np.transpose(v, (0, 2, 1))
    return X


class _Escala:
    """MinMax por coluna, ajustado no periodo de treino."""

    def __init__(self, df_treino: pd.DataFrame):
        self.min = df_treino.min()
        self.max = df_treino.max()
        amp = (self.max - self.min).replace(0, 1.0)
        self.amp = amp.fillna(1.0)
        self.min = self.min.fillna(0.0)

    def aplicar(self, df: pd.DataFrame) -> pd.DataFrame:
        return (df - self.min[df.columns]) / self.amp[df.columns]


def _selecionar_por_correlacao(y: pd.Series, clima: pd.DataFrame, L: int, corr_minima: float):
    """Como no artigo: mantem as variaveis correlacionadas com o alvo. Usa o maior
    |r| entre defasagens 0..L e a media movel de L passos (efeito acumulado)."""
    tab = {}
    for c in clima.columns:
        x = clima[c]
        melhor = 0.0
        for serie in (x, x.rolling(L, min_periods=1).mean()):
            for k in range(0, L + 1, max(1, L // 7)):
                r = y.corr(serie.shift(k))
                if np.isfinite(r):
                    melhor = max(melhor, abs(r))
        tab[c] = round(melhor, 4)
    sel = [c for c, r in tab.items() if r >= corr_minima]
    if not sel and tab:
        sel = [max(tab, key=tab.get)]
    return sel, tab


# =============================================================================
# Metodo
# =============================================================================
class MetodoLSTMPark2022(MetodoBase):
    id = "lstm"
    nome = "LSTM (Park et al., 2022)"
    referencia = ("Park, K. et al. (2022) Development of Deep Learning Models to Improve the Accuracy of Water "
                  "Levels Time Series Prediction through Multivariate Hydrological Data. Water 14(3):469. "
                  "doi:10.3390/w14030469")
    descricao = ("Rede recorrente empilhada (LSTM/GRU 50 -> Dropout 0.25 -> 50 -> Dense 25 -> Dense 1, ReLU, Adam, "
                 "MSE, janela de 14 dias) que preve a vazao do proximo passo a partir da propria vazao e das series "
                 "hidroclimatologicas do GEE. Residuos grandes em relacao a incerteza do modelo (MC-dropout + "
                 "dispersao na validacao) viram probabilidade de anomalia.")
    aviso = "Treinar exige GPU para series horarias longas; no CPU use poucas epocas ou o modo grupo."
    suporta_grupo = True
    parametros = [
        Parametro("celula", "Celula recorrente", "LSTM", "escolha", opcoes=["LSTM", "GRU"],
                  ajuda="o artigo compara LSTM e GRU (GRU foi melhor nos picos)"),
        Parametro("ativacao", "Ativacao", "relu", "escolha", opcoes=["relu", "tanh"],
                  ajuda="relu = artigo; tanh = padrao das LSTMs, mais rapida (cuDNN)"),
        Parametro("janela_dias", "Janela de entrada (dias)", 14, "int", 2, 60, 1, ajuda="artigo: 14 dias"),
        Parametro("horizonte", "Horizonte (passos a frente)", 1, "int", 1, 14, 1,
                  ajuda="1 = proximo passo; maior = depende menos da propria vazao"),
        Parametro("unidades", "Unidades por camada recorrente", 50, "int", 8, 256, 2, ajuda="artigo: 50"),
        Parametro("n_camadas", "Camadas recorrentes", 2, "int", 1, 4, 1, ajuda="artigo: 2"),
        Parametro("dropout", "Dropout", 0.25, "float", 0.0, 0.6, 0.05, ajuda="artigo: 0.25"),
        Parametro("unidades_densa", "Unidades da camada densa", 25, "int", 4, 128, 1, ajuda="artigo: 25"),
        Parametro("usar_vazao_passada", "Usar a propria vazao como entrada", True, "bool",
                  ajuda="artigo: sim (autorregressivo). Sem ela, vira um modelo chuva-vazao puro"),
        Parametro("usar_montante", "Usar vazao de montante como entrada", False, "bool",
                  ajuda="acrescenta a soma das vazoes de montante (quando houver)"),
        Parametro("sazonalidade", "Codificar dia do ano (sen/cos)", False, "bool", calibravel=False),
        Parametro("selecao_variaveis", "Selecao das variaveis do GEE", "todas", "escolha",
                  opcoes=["todas", "correlacao"], ajuda="'correlacao' = criterio do artigo"),
        Parametro("corr_minima", "Correlacao minima |r|", 0.3, "float", 0.0, 0.9, 0.05),
        Parametro("fracao_treino", "Fracao de treino", 0.75, "float", 0.5, 0.9, 0.05,
                  ajuda="artigo: 74.9% treino / 25.1% previsao", calibravel=False),
        Parametro("fracao_validacao", "Fracao do treino p/ validacao", 0.15, "float", 0.05, 0.4, 0.05,
                  calibravel=False),
        Parametro("epocas", "Epocas (maximo)", 600, "int", 5, 1000, 5, ajuda="artigo: 600; ha' parada antecipada"),
        Parametro("paciencia", "Paciencia (parada antecipada)", 30, "int", 3, 200, 1, calibravel=False),
        Parametro("lote", "Tamanho do lote", 32, "int", 8, 512, 8),
        Parametro("taxa_aprendizado", "Taxa de aprendizado (Adam)", 0.001, "float", 0.0001, 0.01, 0.0001),
        Parametro("perda", "Funcao de perda", "mse", "escolha", opcoes=["mse", "huber"],
                  ajuda="artigo: MSE; huber e' mais robusta a anomalias no treino"),
        Parametro("semente", "Semente aleatoria", 42, "int", 0, 9999, 1, calibravel=False),
        # ---- deteccao (nao exigem retreino) ----
        Parametro("amostras_mc", "Amostras MC-dropout", 20, "int", 0, 100, 5, grupo="deteccao",
                  ajuda="0 = sem MC-dropout (so' a dispersao da validacao)"),
        Parametro("escala_por_chuva", "Escala do residuo separada p/ chuva recente alta", True, "bool",
                  ajuda="cheias naturais tem residuos maiores; evita alarmes em toda cheia"),
        Parametro("limpeza_entradas", "Limpar entradas suspeitas (2a passada)", True, "bool", grupo="deteccao"),
        Parametro("limiar_limpeza", "Limiar p/ limpar entrada", 0.99, "float", 0.8, 0.9999, 0.001,
                  grupo="deteccao"),
        Parametro("limpeza_max_dias", "Limpar so' trechos suspeitos de ate' (dias)", 1.0, "float", 0.1, 10.0, 0.1,
                  grupo="deteccao", ajuda="trechos longos nao sao limpos: a rede passaria a se alimentar das proprias "
                                          "previsoes e se afastaria da realidade (falso alarme em serie)"),
    ]

    # ------------------------------------------------------------------------
    def _dispositivo(self):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _vars_clima(self, dados, codigos):
        if not dados.clima:
            return []
        conj = None
        for c in codigos:
            if c in dados.clima:
                s = set(dados.clima[c].columns)
                conj = s if conj is None else conj & s
        return sorted(conj or [])

    def _montante(self, dados, cod, vazao):
        mont = dados.montantes(cod)
        if not mont:
            return None
        idx = vazao[cod].index
        return sum(vazao[m].reindex(idx) for m in mont)

    def _regime(self, dados, cod, p, cal):
        ativ = self._chuva_recente(dados, cod, p)
        if ativ is None or cal.get("limiar_chuva") is None:
            return np.zeros(len(dados.vazao[cod]), bool)
        return np.nan_to_num(ativ) > cal["limiar_chuva"]

    def _chuva_recente(self, dados, cod, p):
        """chuva acumulada nos ultimos ~3 dias (indicador de periodo de cheia)."""
        v = dados.variavel_chuva
        if not v or cod not in dados.clima or v not in dados.clima[cod]:
            return None
        k = max(1, int(round(3 * _passos_por_dia(dados.freq))))
        return dados.clima[cod][v].reindex(dados.vazao[cod].index).rolling(k, min_periods=1).sum().values

    def _cortes(self, y: pd.Series, p):
        """Datas de corte treino/validacao/teste (cronologico, sobre os dados validos)."""
        idx = y.dropna().index
        if len(idx) < 20:
            idx = y.index
        t_fim_treino = idx[int(len(idx) * p["fracao_treino"]) - 1]
        n_tr = int(len(idx) * p["fracao_treino"])
        t_fim_ajuste = idx[int(n_tr * (1 - p["fracao_validacao"])) - 1]
        return t_fim_ajuste, t_fim_treino

    def _matriz(self, dados, cod, p, vars_sel, estado_est, vazao, area_norm, y_entrada=None):
        """Monta a matriz de entradas (T, n) ja' normalizada para a estacao."""
        q = vazao[cod]
        y = np.log1p(q.clip(lower=0))
        cols = {}
        h = p["horizonte"]
        esc_y = estado_est["escala_y"]
        if p["usar_vazao_passada"]:
            ye = y if y_entrada is None else y_entrada
            ye = ye.interpolate(limit=max(2, estado_est["L"] // 2), limit_area="inside")
            cols["q_passada"] = ((ye - esc_y[0]) / esc_y[1]).shift(h)
        if vars_sel:
            cl = dados.clima[cod][vars_sel].interpolate(limit_area="inside").ffill().bfill()
            cols.update({c: v for c, v in estado_est["escala_clima"].aplicar(cl).items()})
        if p["usar_montante"]:
            qm = self._montante(dados, cod, vazao)
            if qm is None:
                cols["q_montante"] = pd.Series(0.0, index=q.index)
                cols["tem_montante"] = pd.Series(0.0, index=q.index)
            else:
                ym = np.log1p(qm.clip(lower=0)).interpolate(limit=max(2, estado_est["L"] // 2), limit_area="inside")
                cols["q_montante"] = (ym - estado_est["escala_m"][0]) / estado_est["escala_m"][1]
                cols["tem_montante"] = pd.Series(1.0, index=q.index)
        if p["sazonalidade"]:
            doy = q.index.dayofyear.values
            cols["sen_doy"] = pd.Series(np.sin(2 * np.pi * doy / 365.25), index=q.index)
            cols["cos_doy"] = pd.Series(np.cos(2 * np.pi * doy / 365.25), index=q.index)
        if area_norm is not None:
            cols["area"] = pd.Series(area_norm, index=q.index)
        F = pd.DataFrame(cols, index=q.index)
        yn = (y - esc_y[0]) / esc_y[1]
        return F, yn

    # ------------------------------------------------------------------------
    def ajustar(self, dados, codigos, parametros, modo="individual", progresso=None):
        if torch is None:
            raise ImportError("PyTorch nao esta instalado (pip install torch).")
        p = self.completar(parametros)
        disp = self._dispositivo()
        L = max(2, int(round(p["janela_dias"] * _passos_por_dia(dados.freq))))
        vazao = dados.vazao
        vars_clima = self._vars_clima(dados, codigos)

        # areas normalizadas (so' no modo grupo, como atributo estatico)
        area_norm = {c: None for c in codigos}
        if modo == "grupo":
            a = dados.estacoes.reindex(codigos)["area_km2"].astype(float)
            if a.notna().all() and a.nunique() > 1:
                la = np.log(a)
                area_norm = ((la - la.min()) / (la.max() - la.min())).to_dict()

        # ---- escalas, selecao de variaveis e janelas por estacao ----
        por_est = {}
        for cod in codigos:
            y = np.log1p(vazao[cod].clip(lower=0))
            t_aj, t_tr = self._cortes(y, p)
            y_tr = y[:t_aj]
            est = {"L": L, "t_fim_ajuste": t_aj, "t_fim_treino": t_tr,
                   "escala_y": (float(y_tr.min()), float(max(y_tr.max() - y_tr.min(), 1e-6)))}
            if vars_clima:
                if p["selecao_variaveis"] == "correlacao":
                    sel, corr = _selecionar_por_correlacao(y_tr, dados.clima[cod][vars_clima].loc[:t_aj], L,
                                                           p["corr_minima"])
                else:
                    sel, corr = list(vars_clima), {}
                est["vars"], est["correlacoes"] = sel, corr
            else:
                est["vars"], est["correlacoes"] = [], {}
            por_est[cod] = est

        if modo == "grupo":  # mesmas entradas para todas as estacoes: uniao das selecionadas
            uniao = sorted(set().union(*[set(e["vars"]) for e in por_est.values()]))
            for e in por_est.values():
                e["vars"] = uniao

        X_aj, y_aj, X_va, y_va, dono_aj = [], [], [], [], []
        for cod in codigos:
            est = por_est[cod]
            if est["vars"]:
                est["escala_clima"] = _Escala(dados.clima[cod][est["vars"]].loc[:est["t_fim_ajuste"]])
            if p["usar_montante"]:
                qm = self._montante(dados, cod, vazao)
                if qm is not None:
                    ym = np.log1p(qm.clip(lower=0))[:est["t_fim_ajuste"]]
                    est["escala_m"] = (float(ym.min()), float(max(ym.max() - ym.min(), 1e-6)))
            F, yn = self._matriz(dados, cod, p, est["vars"], est, vazao, area_norm[cod])
            est["colunas"] = list(F.columns)
            X = _janelas(F.values.astype(np.float32), L)
            ok = np.isfinite(X).all(axis=(1, 2)) & np.isfinite(yn.values)
            t = F.index
            m_aj = ok & (t <= est["t_fim_ajuste"])
            m_va = ok & (t > est["t_fim_ajuste"]) & (t <= est["t_fim_treino"])
            X_aj.append(X[m_aj]); y_aj.append(yn.values[m_aj]); dono_aj += [cod] * int(m_aj.sum())
            X_va.append(X[m_va]); y_va.append(yn.values[m_va])

        def treinar(Xa, ya, Xv, yv, rotulo, frac0, frac1):
            torch.manual_seed(p["semente"]); np.random.seed(p["semente"])
            rede = RedePark2022(Xa.shape[2], p["celula"], p["ativacao"], p["unidades"], p["n_camadas"],
                                p["dropout"], p["unidades_densa"]).to(disp)
            opt = torch.optim.Adam(rede.parameters(), lr=p["taxa_aprendizado"])
            fperda = nn.MSELoss() if p["perda"] == "mse" else nn.HuberLoss(delta=0.05)
            Xa_t, ya_t = torch.tensor(Xa, device=disp), torch.tensor(ya, dtype=torch.float32, device=disp)
            Xv_t, yv_t = torch.tensor(Xv, device=disp), torch.tensor(yv, dtype=torch.float32, device=disp)
            melhor, melhor_estado, sem_melhora = np.inf, None, 0
            hist = {"treino": [], "validacao": []}
            n = len(Xa_t)
            t0 = time.time()
            for ep in range(p["epocas"]):
                rede.train()
                perm = torch.randperm(n, device=disp)
                soma = 0.0
                for i in range(0, n, p["lote"]):
                    b = perm[i:i + p["lote"]]
                    opt.zero_grad()
                    perda = fperda(rede(Xa_t[b]), ya_t[b])
                    perda.backward()
                    nn.utils.clip_grad_norm_(rede.parameters(), 1.0)
                    opt.step()
                    soma += perda.item() * len(b)
                rede.eval()
                with torch.no_grad():
                    pv = fperda(rede(Xv_t), yv_t).item() if len(Xv_t) else soma / n
                hist["treino"].append(soma / n); hist["validacao"].append(pv)
                if pv < melhor - 1e-7:
                    melhor, sem_melhora = pv, 0
                    melhor_estado = {k: v.detach().clone() for k, v in rede.state_dict().items()}
                else:
                    sem_melhora += 1
                if progresso and ep % 5 == 0:
                    progresso(frac0 + (frac1 - frac0) * min(1.0, ep / max(p["epocas"], 1)),
                              f"{rotulo}: epoca {ep + 1}, perda val {pv:.5f}")
                if sem_melhora >= p["paciencia"]:
                    break
            if melhor_estado is not None:
                rede.load_state_dict(melhor_estado)
            rede.eval()
            return rede, {"historico": hist, "epocas_rodadas": ep + 1, "melhor_val": melhor,
                          "segundos": round(time.time() - t0, 1), "n_ajuste": int(n), "n_validacao": int(len(Xv_t))}

        modelos, info = {}, {"L_passos": L, "dispositivo": str(disp), "modo": modo}
        if modo == "grupo":
            Xa, ya = np.concatenate(X_aj), np.concatenate(y_aj)
            Xv, yv = np.concatenate(X_va), np.concatenate(y_va)
            rede, inf = treinar(Xa, ya, Xv, yv, "modelo global", 0.0, 0.9)
            for cod in codigos:
                modelos[cod] = rede
            info["global"] = inf
        else:
            for k, cod in enumerate(codigos):
                if len(X_aj[k]) < 20:
                    raise ValueError(f"Estacao {cod}: poucas janelas validas para treinar ({len(X_aj[k])}).")
                rede, inf = treinar(X_aj[k], y_aj[k], X_va[k], y_va[k], f"estacao {cod}",
                                    0.9 * k / len(codigos), 0.9 * (k + 1) / len(codigos))
                modelos[cod] = rede
                info[cod] = inf
        for cod in codigos:
            info.setdefault("entradas", {})[cod] = por_est[cod]["colunas"]
            if por_est[cod]["correlacoes"]:
                info.setdefault("correlacoes", {})[cod] = por_est[cod]["correlacoes"]
        estado = EstadoAjuste(self.id, p, modo, list(codigos),
                              conteudo={"modelos": modelos, "por_estacao": por_est, "area_norm": area_norm},
                              info=info)
        # calibra a escala dos residuos (fora da amostra de ajuste: validacao).
        # Os residuos sao assimetricos (a rede subestima subidas de cheia), entao
        # cada lado ganha sua propria escala e cauda t de Student.
        for cod in codigos:
            mu, sd, yn = self._prever(estado, dados, cod, vazao, n_mc=p.get("amostras_mc", 20))
            est = por_est[cod]
            t = yn.index
            r = yn.values - mu
            ativ = self._chuva_recente(dados, cod, p)
            m_va = (t > est["t_fim_ajuste"]) & (t <= est["t_fim_treino"]) & np.isfinite(r)
            m_nt = (t <= est["t_fim_treino"]) & np.isfinite(r)
            cal = {"limiar_chuva": None}
            if ativ is not None and p["escala_por_chuva"]:
                cal["limiar_chuva"] = float(np.nanquantile(ativ[m_nt], 0.75))
            for lado, sinal in (("pos", 1), ("neg", -1)):
                for regime in ("seco", "chuvoso"):
                    m_lado = sinal * r > 0
                    if cal["limiar_chuva"] is not None:
                        m_reg = (ativ > cal["limiar_chuva"]) if regime == "chuvoso" else (ativ <= cal["limiar_chuva"])
                    else:
                        m_reg = np.ones(len(r), bool)
                    m = m_va & m_lado & m_reg
                    if m.sum() < 60:  # validacao curta: usa tambem o periodo de ajuste
                        m = m_nt & m_lado & m_reg
                    if m.sum() < 30:  # ainda pouco: ignora o regime
                        m = m_nt & m_lado
                    s_lado, nu = ajustar_meia_t(r[m])
                    sd_med = float(np.nanmedian(sd[m])) if m.any() and np.isfinite(sd[m]).any() else 0.0
                    cal[f"{lado}_{regime}"] = {
                        "escala": float(np.sqrt(max(s_lado ** 2 - sd_med ** 2, 0.25 * s_lado ** 2))),
                        "nu": nu, "n": int(m.sum())}
            est["calibracao_residuo"] = cal
        info["calibracao_residuo"] = {c: por_est[c]["calibracao_residuo"] for c in codigos}
        if progresso:
            progresso(1.0, "treino concluido")
        return estado

    # ------------------------------------------------------------------------
    def _prever(self, estado, dados, cod, vazao, n_mc=0, y_entrada=None):
        p = estado.parametros
        est = estado.conteudo["por_estacao"][cod]
        rede = estado.conteudo["modelos"][cod]
        F, yn = self._matriz(dados, cod, p, est["vars"], est, vazao, estado.conteudo["area_norm"].get(cod),
                             y_entrada=y_entrada)
        X = _janelas(F.values.astype(np.float32), est["L"])
        ok = np.isfinite(X).all(axis=(1, 2))
        mu = np.full(len(F), np.nan)
        sd = np.full(len(F), np.nan)
        if ok.any():
            disp = next(rede.parameters()).device
            Xt = torch.tensor(X[ok], device=disp)
            with torch.no_grad():
                if n_mc and n_mc > 1:
                    rede.train()  # MC-dropout: dropout ligado na inferencia
                    amostras = torch.stack([rede(Xt) for _ in range(n_mc)]).cpu().numpy()
                    rede.eval()
                    mu[ok], sd[ok] = amostras.mean(0), amostras.std(0)
                else:
                    rede.eval()
                    mu[ok] = rede(Xt).cpu().numpy()
                    sd[ok] = 0.0
        return mu, sd, yn

    def pontuar(self, estado, dados, codigos, vazao=None, parametros=None, nivel=0.99):
        p = dict(estado.parametros)
        p.update({k: v for k, v in (parametros or {}).items() if k in p})
        vazao = vazao or dados.vazao
        saida = {}
        for cod in codigos:
            est = estado.conteudo["por_estacao"][cod]
            e0, e1 = est["escala_y"]
            cal = est["calibracao_residuo"]
            mu, sd, yn = self._prever(estado, dados, cod, vazao, n_mc=p["amostras_mc"])
            reg = self._regime(dados, cod, p, cal)
            z, prob = _z_prob(yn.values, mu, sd, cal, reg)
            max_run = max(2, int(round(p.get("limpeza_max_dias", 1.0) * _passos_por_dia(dados.freq))))
            if p["limpeza_entradas"] and p["usar_vazao_passada"]:
                suspeito = _so_curtos(prob >= p["limiar_limpeza"], max_run)
                if suspeito.any():
                    y_log = np.log1p(vazao[cod].clip(lower=0))
                    # troca a vazao de ENTRADA suspeita pela prevista e repete (ate' 3x)
                    for _ in range(3):
                        y_limpo = y_log.copy()
                        y_limpo[suspeito] = mu[suspeito] * e1 + e0
                        mu, sd, _ = self._prever(estado, dados, cod, vazao, n_mc=p["amostras_mc"],
                                                 y_entrada=y_limpo)
                        z, prob = _z_prob(yn.values, mu, sd, cal, reg)
                        novo = _so_curtos(prob >= p["limiar_limpeza"], max_run)
                        if (novo == suspeito).all():
                            break
                        suspeito = novo
            sd0 = np.nan_to_num(sd)
            esc_p, nu_p = _escolher(cal, "pos", reg)
            esc_n, nu_n = _escolher(cal, "neg", reg)
            s_pos = np.sqrt(esc_p ** 2 + sd0 ** 2) * e1
            s_neg = np.sqrt(esc_n ** 2 + sd0 ** 2) * e1
            mu_log = mu * e1 + e0
            from scipy.stats import t as student
            idx = vazao[cod].index
            conj = np.where(idx <= est["t_fim_ajuste"], "treino",
                            np.where(idx <= est["t_fim_treino"], "validacao", "teste"))
            saida[cod] = pd.DataFrame({
                "previsto": np.expm1(mu_log).clip(min=0),
                "lo": np.expm1(mu_log - student.ppf((1 + nivel) / 2, nu_n) * s_neg).clip(min=0),
                "hi": np.expm1(mu_log + student.ppf((1 + nivel) / 2, nu_p) * s_pos),
                "z": z,
                "p_metodo": prob,
                "conjunto": conj,
            }, index=idx)
        return saida


def _so_curtos(mask: np.ndarray, max_run: int) -> np.ndarray:
    """Mantem so' as sequencias de True com ate' max_run passos (picos), descarta as longas."""
    out = np.zeros_like(mask, dtype=bool)
    n, i = len(mask), 0
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if j - i <= max_run:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def _escolher(cal, lado, regime_chuvoso):
    """escala e nu por instante, conforme o regime (seco/chuvoso)."""
    s = np.where(regime_chuvoso, cal[f"{lado}_chuvoso"]["escala"], cal[f"{lado}_seco"]["escala"])
    nu = np.where(regime_chuvoso, cal[f"{lado}_chuvoso"]["nu"], cal[f"{lado}_seco"]["nu"])
    return s, nu


def _z_prob(y, mu, sd, cal, regime_chuvoso):
    """residuo padronizado com escala/cauda do lado (acima/abaixo) e do regime."""
    r = y - mu
    sd0 = np.nan_to_num(sd)
    pos = r > 0
    sp, nup = _escolher(cal, "pos", regime_chuvoso)
    sn, nun = _escolher(cal, "neg", regime_chuvoso)
    esc = np.where(pos, sp, sn)
    nu = np.where(pos, nup, nun)
    z = r / np.sqrt(esc ** 2 + sd0 ** 2)
    return z, prob_de_t(z, nu)


def _passos_por_dia(freq):
    from ..dados import passos_por_dia
    return passos_por_dia(freq)
