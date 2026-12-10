"""
Conversao de residuos em probabilidade de anomalia, combinacao de evidencias
e extracao de "regioes" (eventos) anomalos.

Sem rotulos, a "probabilidade" e' a de o desvio NAO ser explicado pela
incerteza do modelo: p = 2*Phi(|z|) - 1, com z = residuo / sigma.
p = 0.99 equivale a |z| = 2.58 (fora do intervalo de 99%).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def sigma_robusto(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return np.nan
    s = 1.4826 * np.median(np.abs(x - np.median(x)))
    return float(s) if s > 0 else float(np.std(x) or 1e-6)


def prob_de_z(z) -> np.ndarray:
    z = np.abs(np.asarray(z, float))
    p = 2 * norm.cdf(z) - 1
    return np.where(np.isfinite(z), p, np.nan)


def z_de_prob(p: float) -> float:
    return float(norm.ppf((1 + p) / 2))


def prob_de_t(z, nu) -> np.ndarray:
    """Como prob_de_z, mas com cauda t de Student (nu graus de liberdade).
    nu pode ser escalar ou um array do mesmo tamanho de z."""
    from scipy.stats import t as student
    z = np.abs(np.asarray(z, float))
    p = 2 * student.cdf(z, np.asarray(nu, float)) - 1
    return np.where(np.isfinite(z), p, np.nan)


def t_de_prob(p: float, nu: float) -> float:
    from scipy.stats import t as student
    return float(student.ppf((1 + p) / 2, nu))


def ajustar_meia_t(r, nus=(3, 4, 6, 10, 30, 100)):
    """Ajusta escala e graus de liberdade de uma 'meia' distribuicao t a |r|
    (um lado do residuo). Escala robusta + nu por maxima verossimilhanca.
    nu >= 3 (variancia finita): com nu < 3 a cauda fica tao pesada que nem
    picos de 5x a vazao ultrapassam p = 0.99."""
    from scipy.stats import t as student
    a = np.abs(np.asarray(r, float))
    a = a[np.isfinite(a)]
    if len(a) < 20:
        s = sigma_robusto(np.r_[a, -a]) if len(a) else 1.0
        return (s if np.isfinite(s) and s > 0 else 1.0), 30.0
    melhor = (None, -np.inf)
    for nu in nus:
        s = np.median(a) / student.ppf(0.75, nu)  # mediana da meia-t = quantil 75% da t
        if s <= 0:
            continue
        ll = np.sum(student.logpdf(a / s, nu) - np.log(s))
        if ll > melhor[1]:
            melhor = ((float(s), float(nu)), ll)
    return melhor[0] if melhor[0] else (float(np.median(a) / 0.674 or 1.0), 30.0)


def noisy_or(*probs, pesos=None) -> np.ndarray:
    """P(anomalia) = 1 - prod(1 - w_i p_i). NaN conta como 0 (sem evidencia)."""
    pesos = pesos or [1.0] * len(probs)
    resto = np.ones_like(np.asarray(probs[0], float))
    for p, w in zip(probs, pesos):
        p = np.nan_to_num(np.asarray(p, float), nan=0.0)
        resto *= 1 - w * p
    return 1 - resto


def suavizar(p: pd.Series, janela: int) -> pd.Series:
    """Media movel centrada da probabilidade (reduz alarmes isolados)."""
    if janela <= 1:
        return p
    return p.rolling(janela, center=True, min_periods=1).mean()


def extrair_eventos(p: pd.Series, limiar: float, duracao_minima: int = 1,
                    intervalo_fusao: int = 0, extra: pd.DataFrame | None = None) -> pd.DataFrame:
    """Regioes contiguas com p >= limiar. Regioes separadas por <= intervalo_fusao
    passos sao fundidas; regioes com < duracao_minima passos sao descartadas."""
    acima = (p.fillna(0).values >= limiar)
    n = len(acima)
    blocos = []
    i = 0
    while i < n:
        if acima[i]:
            j = i
            while j < n and acima[j]:
                j += 1
            blocos.append([i, j])
            i = j
        else:
            i += 1
    fund = []
    for b in blocos:
        if fund and b[0] - fund[-1][1] <= intervalo_fusao:
            fund[-1][1] = b[1]
        else:
            fund.append(b)
    linhas = []
    idx = p.index
    for a, b in fund:
        if b - a < duracao_minima:
            continue
        trecho = p.iloc[a:b]
        lin = {"inicio": idx[a], "fim": idx[b - 1], "passos": b - a,
               "p_max": float(trecho.max()), "p_media": float(trecho.mean())}
        if extra is not None:
            for c in extra.columns:
                lin[c] = float(np.nanmax(extra[c].iloc[a:b].values)) if extra[c].iloc[a:b].notna().any() else np.nan
        linhas.append(lin)
    cols = ["inicio", "fim", "passos", "p_max", "p_media"] + (list(extra.columns) if extra is not None else [])
    return pd.DataFrame(linhas, columns=cols)


def mascara_eventos(index: pd.Index, eventos: pd.DataFrame) -> np.ndarray:
    m = np.zeros(len(index), bool)
    for _, e in eventos.iterrows():
        m |= (index >= e["inicio"]) & (index <= e["fim"])
    return m
