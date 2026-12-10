"""
Balizamento regional: as estacoes vizinhas como referencia.

Para cada estacao i, uma regressao ROBUSTA (Huber, em log) preve log(1+Q_i)
a partir das vizinhas mais correlacionadas, cada uma com a sua defasagem
(tempo de viagem, positivo ou negativo):

    log(1+Q_i(t)) ~ a + sum_j b_j * log(1+Q_j(t - lag_ij))

ajustada no periodo de treino/validacao. O residuo diz se a estacao esta
COERENTE com as vizinhas (residuo pequeno -> se todas sobem/descem juntas,
e' evento hidrologico real) ou DESCOLADA delas (residuo grande -> suspeita
de defeito NESSA estacao).

Usos no pipeline:
  * evidencia extra (p_regional);
  * atribuir a violacao montante>jusante a' estacao que mais se desviou;
  * modo 'confirmar': um alarme do LSTM so' vale se a estacao tambem se
    descolar das vizinhas.
"""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .probabilidade import ajustar_meia_t, prob_de_t


def _defasagem_assinada(a: pd.Series, b: pd.Series, max_passos: int) -> int:
    """lag k que maximiza corr(a(t-k), b(t)) em variacoes de log; k pode ser negativo."""
    da, db = a.diff(), b.diff()
    melhor, cmax = 0, -np.inf
    for k in range(-max_passos, max_passos + 1):
        c = da.shift(k).corr(db)
        if np.isfinite(c) and c > cmax:
            melhor, cmax = k, c
    return melhor


def _huber(X: np.ndarray, y: np.ndarray, iteracoes: int = 15, delta: float = 1.345):
    """Regressao robusta de Huber por minimos quadrados reponderados (IRLS)."""
    X1 = np.c_[np.ones(len(X)), X]
    w = np.ones(len(y))
    beta = np.linalg.lstsq(X1, y, rcond=None)[0]
    for _ in range(iteracoes):
        r = y - X1 @ beta
        s = 1.4826 * np.median(np.abs(r - np.median(r))) or 1e-6
        u = np.abs(r) / (delta * s)
        w = np.where(u <= 1, 1.0, 1.0 / np.maximum(u, 1e-12))
        sw = np.sqrt(w)
        beta = np.linalg.lstsq(X1 * sw[:, None], y * sw, rcond=None)[0]
    return beta


def balizamento_regional(dados, codigos: List[str], treino: Dict[str, np.ndarray],
                         vazao: Optional[Dict[str, pd.Series]] = None, max_vizinhas: int = 3,
                         max_defasagem_dias: float = 3.0) -> Dict[str, pd.DataFrame]:
    """Devolve, por estacao: q_ref (vazao esperada pelas vizinhas), z_regional, p_regional.
    treino[cod] = mascara booleana (mesmo indice da vazao) do periodo de ajuste."""
    from .dados import passos_por_dia
    vazao = vazao or dados.vazao
    todos = [c for c in dados.codigos if c in vazao]
    if len(todos) < 2:
        return {}
    idx = vazao[todos[0]].index
    L = {c: np.log1p(vazao[c].reindex(idx).clip(lower=0)) for c in todos}
    max_p = int(round(max_defasagem_dias * passos_por_dia(dados.freq)))
    saida = {}
    for i in codigos:
        if i not in L:
            continue
        outras = [j for j in todos if j != i]
        # vizinhas = as mais correlacionadas (em log) no periodo de treino
        m_tr = pd.Series(treino.get(i, np.ones(len(idx), bool)), index=vazao[i].index).reindex(idx).fillna(False).values
        corr = {j: L[i][m_tr].corr(L[j][m_tr]) for j in outras}
        viz = [j for j in sorted(corr, key=lambda j: -np.nan_to_num(corr[j]))[:max_vizinhas]
               if np.isfinite(corr[j]) and corr[j] > 0.3]
        if not viz:
            continue
        lags = {j: _defasagem_assinada(L[j], L[i], max_p) for j in viz}
        Xs = {j: L[j].shift(lags[j]) for j in viz}
        y = L[i]
        ref = np.full(len(idx), np.nan)
        usadas = np.array([""] * len(idx), dtype=object)
        # um modelo para cada combinacao de vizinhas disponiveis (falhas nas vizinhas)
        for k in range(len(viz), 0, -1):
            for sub in combinations(viz, k):
                X = np.column_stack([Xs[j].values for j in sub])
                ok_x = np.isfinite(X).all(axis=1)
                alvo = np.isnan(ref) & ok_x
                if not alvo.any():
                    continue
                ajuste = ok_x & np.isfinite(y.values) & m_tr
                if ajuste.sum() < 30:
                    continue
                beta = _huber(X[ajuste], y.values[ajuste])
                ref[alvo] = beta[0] + X[alvo] @ beta[1:]
                usadas[alvo] = ",".join(sub)
        r = y.values - ref
        m_cal = m_tr & np.isfinite(r)
        cal = {}
        for lado, sinal in (("pos", 1), ("neg", -1)):
            cal[lado] = ajustar_meia_t(r[m_cal & (sinal * r > 0)])
        esc = np.where(r > 0, cal["pos"][0], cal["neg"][0])
        nu = np.where(r > 0, cal["pos"][1], cal["neg"][1])
        z = r / esc
        saida[i] = pd.DataFrame({"q_ref": np.expm1(ref).clip(min=0), "z_regional": z,
                                 "p_regional": prob_de_t(z, nu), "vizinhas_usadas": usadas}, index=idx)
        df = saida[i].reindex(vazao[i].index)
        df.attrs.update({"vizinhas": viz, "defasagens": lags})
        saida[i] = df
    return saida
