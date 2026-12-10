"""Metricas de previsao (as do artigo de Park et al. 2022) e de deteccao."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks


def _limpar(obs, sim):
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    ok = np.isfinite(obs) & np.isfinite(sim)
    return obs[ok], sim[ok]


def nse(obs, sim):
    o, s = _limpar(obs, sim)
    return np.nan if len(o) < 2 else 1 - np.sum((o - s) ** 2) / np.sum((o - o.mean()) ** 2)


def r2(obs, sim):
    o, s = _limpar(obs, sim)
    return np.nan if len(o) < 2 else np.corrcoef(o, s)[0, 1] ** 2


def rmse(obs, sim):
    o, s = _limpar(obs, sim)
    return np.sqrt(np.mean((o - s) ** 2)) if len(o) else np.nan


def mae(obs, sim):
    o, s = _limpar(obs, sim)
    return np.mean(np.abs(o - s)) if len(o) else np.nan


def mrpe(obs, sim, quantil_pico=0.95, distancia=7):
    """Mean Relative Peak Error: erro relativo medio nos picos observados
    (maximos locais acima do quantil 'quantil_pico')."""
    o, s = np.asarray(obs, float), np.asarray(sim, float)
    ok = np.isfinite(o) & np.isfinite(s)
    if ok.sum() < 10:
        return np.nan
    o2 = np.where(ok, o, -np.inf)
    picos, _ = find_peaks(o2, height=np.nanquantile(o[ok], quantil_pico), distance=distancia)
    picos = [p for p in picos if ok[p] and o[p] > 0]
    if not picos:
        return np.nan
    return float(np.mean(np.abs(o[picos] - s[picos]) / o[picos]))


def metricas_previsao(obs, sim) -> dict:
    return {"NSE": nse(obs, sim), "R2": r2(obs, sim), "RMSE": rmse(obs, sim),
            "MAE": mae(obs, sim), "MRPE": mrpe(obs, sim)}


def classificar_nse(v) -> str:
    """Escala usada no artigo (Moriasi et al.)."""
    if not np.isfinite(v):
        return "-"
    return "muito bom" if v > 0.75 else "bom" if v > 0.65 else "aceitavel" if v >= 0.5 else "insatisfatorio"


def metricas_deteccao(pred, real) -> dict:
    """Precisao / revocacao / F1 ponto a ponto + revocacao por evento.
    So' faz sentido quando ha' gabarito (dados sinteticos ou anomalias injetadas)."""
    p = np.asarray(pred, bool)
    r = np.asarray(real, bool)
    tp, fp, fn = int((p & r).sum()), int((p & ~r).sum()), int((~p & r).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rev = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rev / (prec + rev) if prec + rev else 0.0
    # revocacao por evento: um evento real conta como detectado se >=1 ponto foi sinalizado
    ev_tot = ev_det = 0
    i, n = 0, len(r)
    while i < n:
        if r[i]:
            j = i
            while j < n and r[j]:
                j += 1
            ev_tot += 1
            ev_det += bool(p[i:j].any())
            i = j
        else:
            i += 1
    return {"TP": tp, "FP": fp, "FN": fn, "Precisao": prec, "Revocacao": rev, "F1": f1,
            "Eventos_reais": ev_tot, "Revocacao_evento": ev_det / ev_tot if ev_tot else np.nan}


def tabela_metricas(resultados: dict, conjunto: str = "teste") -> pd.DataFrame:
    linhas = []
    for cod, r in resultados.items():
        df = r.serie if conjunto is None else r.serie[r.serie["conjunto"] == conjunto]
        m = metricas_previsao(df["vazao"], df["previsto"])
        lin = {"Estacao": cod, **{k: round(v, 4) if np.isfinite(v) else v for k, v in m.items()},
               "Classe NSE": classificar_nse(m["NSE"]),
               "% anomalo": round(100 * df["anomalia"].mean(), 2),
               "Eventos": int(((r.eventos["inicio"] >= df.index.min()) & (r.eventos["inicio"] <= df.index.max())).sum())
               if len(r.eventos) else 0}
        if "gabarito" in df and df["gabarito"].notna().any():
            md = metricas_deteccao(df["anomalia"], df["gabarito"].fillna(False).astype(bool))
            lin.update({k: round(md[k], 4) for k in ["Precisao", "Revocacao", "F1", "Revocacao_evento"]})
        if "indicador" in df and df["indicador"].any():
            ind = df["indicador"].astype(bool)
            lin["Passos c/ indicador"] = int(ind.sum())
            lin["% indicador sinalizado"] = round(100 * df.loc[ind, "anomalia"].mean(), 1)
        linhas.append(lin)
    return pd.DataFrame(linhas)
