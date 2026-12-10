"""
Gera um conjunto de dados SINTETICO no mesmo formato esperado para os dados
reais, para testar o pipeline e o app sem depender do Drive:

  dados_exemplo/
    estacoes.csv                    codigo, nome, lat, lon, area_km2, codigo_jusante
    bacias.geojson                  poligonos das bacias incrementais
    vazao/{codigo}_VazaoTelemetrica.csv
    gee/{codigo}_GEE.csv            precipitacao, temperatura, ponto de orvalho, ...
    gabarito/{codigo}_gabarito.csv  anomalias INJETADAS (so' existe no exemplo)

Rede: A e B (cabeceiras) -> C -> D (exutorio). A vazao de jusante e' a soma
da contribuicao local com a vazao de montante defasada 1 dia, como num rio real.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

ESTACOES = pd.DataFrame([
    # codigo,   nome,               lat,     lon,     area_km2, jusante
    ("99000010", "Exemplo Alto A",  -19.30, -43.60, 1200.0, "99000030"),
    ("99000020", "Exemplo Alto B",  -19.75, -43.55,  900.0, "99000030"),
    ("99000030", "Exemplo Medio C", -19.50, -43.15, 3100.0, "99000040"),
    ("99000040", "Exemplo Foz D",   -19.45, -42.70, 5200.0, None),
], columns=["codigo", "nome", "lat", "lon", "area_km2", "codigo_jusante"])

# area INCREMENTAL de cada sub-bacia (contribuicao local)
AREA_LOCAL = {"99000010": 1200.0, "99000020": 900.0, "99000030": 1000.0, "99000040": 2100.0}


def _chuva(rng, datas, base_umida, n):
    doy = datas.dayofyear.values
    sazonal = 0.5 + 0.5 * np.cos(2 * np.pi * (doy - 15) / 365.25)          # maximo em jan
    p_ocorre = 0.08 + 0.55 * sazonal
    # campo regional comum + ruido local -> chuvas correlacionadas entre bacias
    u_reg = rng.random(n)
    out = {}
    for cod in ESTACOES.codigo:
        u = 0.7 * u_reg + 0.3 * rng.random(n)
        ocorre = u < p_ocorre
        qtd = rng.gamma(0.8, 9.0 + 10 * sazonal, n)
        out[cod] = np.where(ocorre, qtd, 0.0) * base_umida
    return out


def _modelo_chuva_vazao(p, etp, area_km2):
    """Balanco de agua no solo + 2 reservatorios lineares (mm/dia -> m3/s)."""
    n = len(p)
    s, rq, rl = 150.0, 5.0, 80.0
    smax = 300.0
    q = np.zeros(n)
    for t in range(n):
        et = etp[t] * min(s / smax, 1.0)
        s = s + p[t] - et
        exc = max(s - smax, 0.0)
        perc = 0.02 * s * (s / smax) ** 2
        s = min(max(s - exc - perc, 0.0), smax)
        rq += exc * 0.8 + 0.15 * max(p[t] - 20, 0)   # parcela rapida
        rl += perc + exc * 0.2
        qr, ql = rq * 0.35, rl * 0.02
        rq -= qr
        rl -= ql
        q[t] = qr + ql
    return q * area_km2 / 86.4


def _injetar(rng, q, inicio_livre=30):
    """Injeta anomalias tipicas de telemetria. Devolve (q_obs, gabarito, tipo)."""
    q = q.copy()
    n = len(q)
    gab = np.zeros(n, bool)
    tipo = np.array([""] * n, dtype=object)
    ocup = np.zeros(n, bool)

    def lugar(dur):
        for _ in range(200):
            i = int(rng.integers(inicio_livre, n - dur - 5))
            if not ocup[max(i - 10, 0): i + dur + 10].any():
                ocup[i: i + dur] = True
                return i
        return None

    anos = n / 365.25
    for _ in range(int(3 * anos)):                     # picos espurios
        d = int(rng.integers(1, 3)); i = lugar(d)
        if i is None: continue
        q[i:i + d] *= rng.uniform(3, 7); gab[i:i + d] = True; tipo[i:i + d] = "pico"
    for _ in range(int(0.6 * anos)):                   # sensor travado
        d = int(rng.integers(7, 20)); i = lugar(d)
        if i is None: continue
        q[i:i + d] = q[i]; gab[i:i + d] = True; tipo[i:i + d] = "travado"
    for _ in range(int(0.2 * anos)):                   # deriva (curva-chave/sedimento)
        d = int(rng.integers(30, 50)); i = lugar(d)
        if i is None: continue
        q[i:i + d] *= np.linspace(1.0, rng.uniform(0.35, 0.55), d); gab[i:i + d] = True; tipo[i:i + d] = "deriva"
    for _ in range(int(0.4 * anos)):                   # degrau (subestima -> jusante < montante)
        d = int(rng.integers(10, 25)); i = lugar(d)
        if i is None: continue
        q[i:i + d] *= rng.uniform(0.3, 0.5); gab[i:i + d] = True; tipo[i:i + d] = "degrau"
    for _ in range(int(0.5 * anos)):                   # zeros
        d = int(rng.integers(2, 6)); i = lugar(d)
        if i is None: continue
        q[i:i + d] = 0.0; gab[i:i + d] = True; tipo[i:i + d] = "zero"
    for _ in range(int(1 * anos)):                     # falhas (NaN -- nao e' anomalia, e' falta)
        d = int(rng.integers(3, 20)); i = lugar(d)
        if i is None: continue
        q[i:i + d] = np.nan
    return q, gab, tipo


def gerar_exemplo(pasta: str = "dados_exemplo", inicio="2014-01-01", fim="2024-12-31", semente=42):
    rng = np.random.default_rng(semente)
    datas = pd.date_range(inicio, fim, freq="D")
    n = len(datas)
    for sub in ["vazao", "gee", "gabarito"]:
        os.makedirs(os.path.join(pasta, sub), exist_ok=True)

    doy = datas.dayofyear.values
    chuva_real = _chuva(rng, datas, 1.0, n)
    temp = 22 + 3.5 * np.cos(2 * np.pi * (doy - 30) / 365.25)
    q_local = {}
    clima = {}
    for cod in ESTACOES.codigo:
        t = temp + rng.normal(0, 1.2, n) - (0.6 if cod in ("99000010", "99000020") else 0)
        etp = np.clip(0.21 * (t + 6) - 1.0 + rng.normal(0, 0.4, n), 0.5, None)
        q_local[cod] = _modelo_chuva_vazao(chuva_real[cod], etp, AREA_LOCAL[cod])
        umid = 0.55 + 0.25 * np.cos(2 * np.pi * (doy - 40) / 365.25) + rng.normal(0, 0.05, n)
        orvalho = t - (100 - np.clip(umid * 100, 20, 100)) / 5
        pvap = 0.6108 * np.exp(17.27 * orvalho / (orvalho + 237.3))
        # o produto de satelite (GEE) tem erro em relacao a chuva "real"
        p_sat = np.clip(chuva_real[cod] * rng.lognormal(0, 0.35, n) + rng.normal(0, 0.3, n), 0, None)
        falso = (chuva_real[cod] == 0) & (rng.random(n) < 0.03)     # chuva falsa do satelite
        p_sat[falso] = rng.gamma(0.7, 3.0, int(falso.sum()))
        sm = np.zeros(n)
        for i in range(1, n):
            sm[i] = 0.97 * sm[i - 1] + 0.004 * p_sat[i]
        clima[cod] = pd.DataFrame({
            "system:index": [d.strftime("%Y%m%d") for d in datas],
            "date": datas.strftime("%Y-%m-%d"),
            "precipitation": p_sat.round(2),
            "temperature_2m": t.round(2),
            "dewpoint_temperature_2m": orvalho.round(2),
            "vapor_pressure_kpa": pvap.round(3),
            "potential_evaporation": etp.round(2),
            "volumetric_soil_water_layer_1": (0.18 + sm).round(4),
            ".geo": "",
        })

    # roteamento: jusante = local + montantes defasados 1 dia
    q_total = {}
    for cod in ["99000010", "99000020", "99000030", "99000040"]:
        q = q_local[cod].copy()
        for m in ESTACOES.loc[ESTACOES.codigo_jusante == cod, "codigo"]:
            q[1:] += q_total[m][:-1]
        q_total[cod] = q

    for k, cod in enumerate(ESTACOES.codigo):
        ruido = rng.lognormal(0, 0.04, n)                # erro de medicao
        q_obs, gab, tipo = _injetar(rng, q_total[cod] * ruido)
        df = pd.DataFrame({"datahora": datas.strftime("%Y-%m-%d 07:00:00"), "vazao": np.round(q_obs, 3)})
        if k == 1:  # um arquivo no padrao brasileiro (;  e  ,) para testar a leitura
            df.to_csv(os.path.join(pasta, "vazao", f"{cod}_VazaoTelemetrica.csv"), sep=";", decimal=",", index=False)
        else:
            df.to_csv(os.path.join(pasta, "vazao", f"{cod}_VazaoTelemetrica.csv"), index=False)
        clima[cod].to_csv(os.path.join(pasta, "gee", f"{cod}_GEE.csv"), index=False)
        pd.DataFrame({"tempo": datas, "anomalia": gab.astype(int), "tipo": tipo}).to_csv(
            os.path.join(pasta, "gabarito", f"{cod}_gabarito.csv"), index=False)

    ESTACOES.to_csv(os.path.join(pasta, "estacoes.csv"), index=False)

    # poligonos simples (hexagonos) em volta de cada estacao
    feats = []
    raios = {"99000010": 0.22, "99000020": 0.2, "99000030": 0.2, "99000040": 0.26}
    centros = {"99000010": (-43.75, -19.25), "99000020": (-43.70, -19.85),
               "99000030": (-43.30, -19.50), "99000040": (-42.90, -19.45)}
    for cod, (cx, cy) in centros.items():
        r = raios[cod]
        ang = np.linspace(0, 2 * np.pi, 9)[:-1] + 0.3
        jit = 1 + 0.15 * np.sin(3 * ang + int(cod[-2]))
        anel = [[round(cx + r * j * np.cos(a) * 1.1, 4), round(cy + r * j * np.sin(a), 4)] for a, j in zip(ang, jit)]
        anel.append(anel[0])
        nome = ESTACOES.set_index("codigo").loc[cod, "nome"]
        feats.append({"type": "Feature", "properties": {"codigo": cod, "nome": nome},
                      "geometry": {"type": "Polygon", "coordinates": [anel]}})
    with open(os.path.join(pasta, "bacias.geojson"), "w") as f:
        json.dump({"type": "FeatureCollection", "features": feats}, f)
    print(f"Dados sinteticos gerados em '{pasta}' ({n} dias, {len(ESTACOES)} estacoes).")


if __name__ == "__main__":
    gerar_exemplo()
