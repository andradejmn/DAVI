"""
Ficha climatica de uma bacia: resumo das series do GEE + vazao + indices
hidrologicos classicos (coeficiente de escoamento, indice de aridez, Q95...).
Os nomes das variaveis sao reconhecidos por trechos do nome, entao funciona
tanto com os dados reais (precip_imerg_mm, temp_c, ...) quanto com outros
exports do GEE (precipitation, temperature_2m, ...).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .dados import passo_frequencia

MESES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]


def _tipo(nome: str) -> Tuple[str, str]:
    """(categoria, agregacao_anual) a partir do nome da variavel."""
    n = nome.lower()
    if "precip" in n or n in ("chuva", "prcp", "pr", "rain") or "chirps" in n:
        return "chuva", "soma"
    if "etp" in n or "potential" in n or "pet" == n:
        return "etp", "soma"
    if "evap" in n or n.startswith("et_") or "evapotransp" in n:
        return "evap", "soma"
    if "orvalho" in n or "dewpoint" in n:
        return "orvalho", "media"
    if "temp" in n:
        return "temperatura", "media"
    if "umid" in n or "humid" in n:
        return "umidade", "media"
    if "vento" in n or "wind" in n:
        return "vento", "media"
    if "press" in n:
        return "pressao", "media"
    if "rad" in n:
        return "radiacao", "media"
    if "soil" in n or "solo" in n:
        return "solo", "media"
    return "outra", "media"


def _diario(dados, cod: str) -> pd.DataFrame:
    """Series agregadas por dia: fluxos somados, estados pela media."""
    cl = dados.clima.get(cod)
    partes = {}
    if cl is not None:
        for c in cl.columns:
            _, ag = _tipo(c)
            r = cl[c].resample("D")
            partes[c] = r.sum(min_count=1) if ag == "soma" else r.mean()
    q = dados.vazao[cod]
    partes["vazao_m3s"] = q.resample("D").mean()
    df = pd.DataFrame(partes)
    a = dados.estacoes.loc[cod, "area_km2"] if cod in dados.estacoes.index else np.nan
    if pd.notna(a) and a > 0:
        df["vazao_mm"] = df["vazao_m3s"] * 86400 / (float(a) * 1e3)
    return df


def ficha(dados, cod: str, analise=None) -> Dict:
    d = _diario(dados, cod)
    e = dados.estacoes.loc[cod] if cod in dados.estacoes.index else None
    area = float(e["area_km2"]) if e is not None and pd.notna(e["area_km2"]) else np.nan
    q = dados.vazao[cod]
    info = {"codigo": cod, "nome": dados.nome(cod), "area_km2": area,
            "periodo": f"{q.dropna().index.min():%d/%m/%Y} a {q.dropna().index.max():%d/%m/%Y}" if q.notna().any() else "-",
            "completude_vazao_pct": 100 * q.notna().mean(),
            "montantes": dados.montantes(cod), "jusante": dados.jusante(cod)}
    variaveis = []
    for c in d.columns:
        if c in ("vazao_m3s", "vazao_mm"):
            continue
        cat, ag = _tipo(c)
        s = d[c].dropna()
        if s.empty:
            continue
        if ag == "soma":
            anual = s.mean() * 365.25
            variaveis.append({"variavel": c, "categoria": cat, "valor": anual, "unidade": "mm/ano",
                              "descricao": "total anual medio"})
        else:
            m = s.groupby(s.index.month).mean()
            variaveis.append({"variavel": c, "categoria": cat, "valor": s.mean(), "unidade": "",
                              "descricao": f"media (mes min {m.min():.1f} / max {m.max():.1f})"})
    info["variaveis"] = pd.DataFrame(variaveis)

    # chuva de referencia = a variavel de chuva do config (ou a 1a encontrada)
    ch = dados.variavel_chuva if dados.variavel_chuva in d.columns else \
        next((v["variavel"] for v in variaveis if v["categoria"] == "chuva"), None)
    etp = next((v["variavel"] for v in variaveis if v["categoria"] == "etp" and "fao" in v["variavel"].lower()),
               next((v["variavel"] for v in variaveis if v["categoria"] == "etp"), None))
    P = d[ch].mean() * 365.25 if ch else np.nan
    E0 = d[etp].mean() * 365.25 if etp else np.nan
    Qmm = d["vazao_mm"].mean() * 365.25 if "vazao_mm" in d else np.nan
    qd = q.dropna()
    ind = {
        "Vazao media (m3/s)": qd.mean(),
        "Q95 - excedida 95% do tempo (m3/s)": qd.quantile(0.05),
        "Q5 - excedida 5% do tempo (m3/s)": qd.quantile(0.95),
        "Vazao especifica (L/s/km2)": 1000 * qd.mean() / area if area == area else np.nan,
        "Lamina escoada (mm/ano)": Qmm,
        f"Chuva ({ch}) (mm/ano)" if ch else "Chuva (mm/ano)": P,
        "Coeficiente de escoamento Q/P": Qmm / P if P and P == P else np.nan,
        f"Indice de aridez ETP/P ({etp})" if etp else "Indice de aridez ETP/P": E0 / P if P and P == P else np.nan,
    }
    if ch:
        pm = d[ch].resample("MS").sum(min_count=1)
        clim_p = pm.groupby(pm.index.month).mean()
        ind["Mes mais chuvoso"] = MESES[int(clim_p.idxmax()) - 1]
        ind["Mes mais seco"] = MESES[int(clim_p.idxmin()) - 1]
        # sazonalidade: fracao da chuva nos 3 meses consecutivos mais chuvosos
        v = np.r_[clim_p.reindex(range(1, 13)).fillna(0).values]
        tri = [v[i] + v[(i + 1) % 12] + v[(i + 2) % 12] for i in range(12)]
        ind["% da chuva no trimestre mais chuvoso"] = 100 * max(tri) / v.sum() if v.sum() else np.nan
    qm = q.groupby(q.index.month).mean()
    if qm.notna().any():
        ind["Mes de maior vazao"] = MESES[int(qm.idxmax()) - 1]
        ind["Mes de menor vazao"] = MESES[int(qm.idxmin()) - 1]
    if analise is not None and cod in analise.resultados:
        r = analise.resultados[cod]
        ind["% do tempo sinalizado como anomalo"] = 100 * r.serie["anomalia"].mean()
        ind["Regioes anomalas"] = len(r.eventos)
    info["indices"] = ind

    # climatologia mensal em mm (mesma unidade -> um unico eixo)
    mens = pd.DataFrame(index=range(1, 13))
    for nome, col in [("chuva", ch), ("ETP", etp), ("vazao (lamina)", "vazao_mm" if "vazao_mm" in d else None)]:
        if col:
            s = d[col].resample("MS").sum(min_count=1)
            mens[nome] = s.groupby(s.index.month).mean()
    mens.index = MESES
    info["mensal_mm"] = mens
    return info
