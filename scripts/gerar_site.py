"""
Gera o site estatico (GitHub Pages) com as simulacoes ja' salvas.

    python scripts/gerar_site.py            # escreve em _site/
    python -m http.server -d _site 8000     # para ver localmente: http://localhost:8000

Le:
  resultados_roraima/simulacao_D.csv  + eventos_anomalos_D.xlsx   (escala diaria)
  resultados_roraima_h/simulacao_h.csv + eventos_anomalos_h.xlsx  (escala horaria)
  dados/01_hidroclimatico/*_hidroclimatico_horario.csv            (chuva, ETP, ficha climatica)
  dados/01_hidroclimatico/atributos_bacias.csv + bacias_estacoes.geojson

Nao precisa de PyTorch: so' pandas + openpyxl. Para atualizar o site, rode a analise
(app ou rodar_diario/rodar_horario), exporte a simulacao (CSV) e o relatorio (Excel)
para as pastas acima e faca push - o GitHub Actions gera e publica de novo.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import shutil

import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ESCALAS = {
    "D": {"nome": "Diária", "sim": "resultados_roraima/simulacao_D.csv",
          "eventos": "resultados_roraima/eventos_anomalos_D.xlsx"},
    "h": {"nome": "Horária", "sim": "resultados_roraima_h/simulacao_h.csv",
          "eventos": "resultados_roraima_h/eventos_anomalos_h.xlsx"},
}
PASTA_DADOS = "dados/01_hidroclimatico"
CHUVA = "precip_imerg_mm"
ETP = "etp_fao56_mm"


# ---------------------------------------------------------------------------
def _arred(v, casas):
    """lista com NaN -> None e arredondada (JSON menor)."""
    a = np.asarray(v, dtype="float64")
    out = np.round(a, casas).tolist()
    return [None if (x is None or math.isnan(x)) else (int(x) if casas == 0 else x) for x in out]


def _num(x, casas=3):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else round(x, casas)


def metricas(obs, sim):
    o, s = np.asarray(obs, float), np.asarray(sim, float)
    ok = np.isfinite(o) & np.isfinite(s)
    o, s = o[ok], s[ok]
    if len(o) < 10:
        return None
    nse = 1 - np.sum((o - s) ** 2) / np.sum((o - o.mean()) ** 2)
    r = np.corrcoef(o, s)[0, 1]
    kge = 1 - math.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2)
    return {"n": int(len(o)), "NSE": _num(nse), "KGE": _num(kge), "R2": _num(r ** 2),
            "RMSE": _num(np.sqrt(np.mean((o - s) ** 2)), 1), "MAE": _num(np.mean(np.abs(o - s)), 1),
            "PBIAS": _num(100 * (s.sum() - o.sum()) / o.sum(), 1)}


def segmentos(mask):
    """[[i0, i1], ...] dos trechos True (inclusivo)."""
    m = np.asarray(mask, bool)
    if not m.any():
        return []
    d = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    ini, fim = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    return [[int(a), int(b)] for a, b in zip(ini, fim)]


def ler_estacoes():
    attr = pd.read_csv(os.path.join(RAIZ, PASTA_DADOS, "atributos_bacias.csv"), dtype={"codigo": str})
    attr = attr.sort_values("ordem_montante_jusante")
    gj = json.load(open(os.path.join(RAIZ, PASTA_DADOS, "bacias_estacoes.geojson"), encoding="utf-8"))
    props = {f["properties"]["codigo"]: f["properties"] for f in gj["features"]}
    est = []
    cods = attr.codigo.tolist()
    for i, r in enumerate(attr.itertuples()):
        p = props.get(r.codigo, {})
        est.append({"codigo": r.codigo, "nome": str(p.get("nome", r.codigo)).title(),
                    "ordem": int(r.ordem_montante_jusante), "area_km2": round(float(r.area_km2), 1),
                    "lat": p.get("lat_est", r.lat_centroide), "lon": p.get("lon_est", r.lon_centroide),
                    "lat_c": r.lat_centroide, "lon_c": r.lon_centroide,
                    "montante": cods[i - 1] if i > 0 else None,
                    "jusante": cods[i + 1] if i + 1 < len(cods) else None})
    return est, gj


def simplificar_geojson(gj, casas=4, passo=2):
    """arredonda coordenadas e pula vertices (o contorno continua fiel na escala do mapa)."""
    def anel(c):
        pts = [[round(x, casas), round(y, casas)] for x, y in c[::passo]]
        if pts[0] != pts[-1]:
            pts.append(pts[0])
        return pts if len(pts) >= 4 else [[round(x, casas), round(y, casas)] for x, y in c]

    feats = []
    for f in gj["features"]:
        g = f["geometry"]
        if g["type"] == "Polygon":
            coords = [anel(a) for a in g["coordinates"]]
        else:
            coords = [[anel(a) for a in p] for p in g["coordinates"]]
        p = f["properties"]
        feats.append({"type": "Feature", "id": p["codigo"],
                      "properties": {"codigo": p["codigo"], "nome": str(p.get("nome", "")).title()},
                      "geometry": {"type": g["type"], "coordinates": coords}})
    return {"type": "FeatureCollection", "features": feats}


def ler_clima(codigo):
    arq = os.path.join(RAIZ, PASTA_DADOS, f"{codigo}_hidroclimatico_horario.csv")
    d = pd.read_csv(arq, usecols=["data_hora_local", CHUVA, ETP, "temp_c", "vazao_mm"],
                    parse_dates=["data_hora_local"]).set_index("data_hora_local")
    return d


def ficha_climatica(d):
    anos = (d.index.max() - d.index.min()).total_seconds() / (365.25 * 86400)
    p = d[CHUVA].sum() / anos
    etp = d[ETP].sum() / anos
    q_frac = d["vazao_mm"].notna().mean()
    q = d["vazao_mm"].mean() * 24 * 365.25 if q_frac > 0 else np.nan
    mens = d.resample("MS").agg({CHUVA: "sum", ETP: "sum", "vazao_mm": "mean"})
    mens["vazao_mm"] = mens["vazao_mm"] * 24 * mens.index.days_in_month
    clim = mens.groupby(mens.index.month).mean()
    return {"chuva_mm_ano": _num(p, 0), "etp_mm_ano": _num(etp, 0), "vazao_mm_ano": _num(q, 0),
            "coef_escoamento": _num(q / p, 2), "aridez": _num(etp / p, 2),
            "temp_media_c": _num(d["temp_c"].mean(), 1),
            "regime": {"chuva": _arred(clim[CHUVA], 0), "etp": _arred(clim[ETP], 0),
                       "vazao": _arred(clim["vazao_mm"], 0)}}


def ler_eventos(arq, estacoes):
    if not os.path.exists(arq):
        return [], []
    ev = pd.read_excel(arq, sheet_name="Eventos")
    ev = ev.drop(columns=[c for c in ["Grafico"] if c in ev.columns])
    ev["Estacao"] = ev["Estacao"].astype(str)
    reg = []
    for r in ev.to_dict("records"):
        o = {}
        for k, v in r.items():
            if isinstance(v, (pd.Timestamp, dt.datetime)):
                o[k] = pd.Timestamp(v).strftime("%Y-%m-%d %H:%M")
            elif isinstance(v, float):
                o[k] = _num(v, 3)
            elif v is None or (isinstance(v, float) and math.isnan(v)):
                o[k] = None
            else:
                o[k] = v if not isinstance(v, (np.integer,)) else int(v)
        reg.append(o)
    par = []
    try:
        p = pd.read_excel(arq, sheet_name="Parametros", header=None)
        for a, b in p.itertuples(index=False, name=None):
            if isinstance(a, str) and not (isinstance(b, float) and math.isnan(b)):
                par.append([a, str(b)])
    except Exception:
        pass
    return reg, par


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default=os.path.join(RAIZ, "_site"))
    ap.add_argument("--sem-downloads", action="store_true", help="nao copia CSV/Excel para o site")
    a = ap.parse_args()

    out = a.saida
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "data"))
    shutil.copy(os.path.join(RAIZ, "site", "index.html"), out)
    open(os.path.join(out, ".nojekyll"), "w").close()

    estacoes, gj = ler_estacoes()
    json.dump(simplificar_geojson(gj), open(os.path.join(out, "data", "bacias.geojson"), "w"),
              separators=(",", ":"))
    clima = {e["codigo"]: ler_clima(e["codigo"]) for e in estacoes}

    meta = {"gerado_em": dt.datetime.now().strftime("%d/%m/%Y %H:%M"), "estacoes": estacoes,
            "chuva": CHUVA, "clima": {c: ficha_climatica(d) for c, d in clima.items()}, "escalas": {}}

    for esc, info in ESCALAS.items():
        arq = os.path.join(RAIZ, info["sim"])
        if not os.path.exists(arq):
            print(f"[aviso] sem {info['sim']} - escala {esc} fora do site")
            continue
        sim = pd.read_csv(arq, parse_dates=["tempo"], dtype={"estacao": str})
        eventos, parametros = ler_eventos(os.path.join(RAIZ, info["eventos"]), estacoes)
        m_esc = {"nome": info["nome"], "metricas": {}, "pct_anomalo": {}, "n_eventos": {},
                 "parametros": parametros, "downloads": []}
        for e in estacoes:
            c = e["codigo"]
            g = sim[sim.estacao == c].sort_values("tempo").set_index("tempo")
            if g.empty:
                continue
            passo = g.index.to_series().diff().median()
            idx = pd.date_range(g.index.min(), g.index.max(), freq=passo)
            g = g.reindex(idx)
            # chuva e ETP na mesma grade (soma no passo)
            cl = clima[c][[CHUVA, ETP]]
            if passo >= pd.Timedelta(days=1):
                cl = cl.resample("D").sum(min_count=1)
            cl = cl.reindex(idx)
            conj = g["conjunto"].fillna("")
            ev_c = [x for x in eventos if str(x.get("Estacao")) == c]
            serie = {
                "t0": idx[0].strftime("%Y-%m-%dT%H:%M:%S"), "passo_h": passo.total_seconds() / 3600,
                "n": len(idx),
                "vazao": _arred(g["vazao"], 1), "previsto": _arred(g["previsto"], 1),
                "lo": _arred(g["lo"], 1), "hi": _arred(g["hi"], 1), "q_ref": _arred(g["q_ref"], 1),
                "p": _arred(g["p_anomalia"], 4), "p_metodo": _arred(g["p_metodo"], 4),
                "p_espacial": _arred(g["p_espacial"], 4),
                "p_regras": _arred(g["p_regras"], 4) if "p_regras" in g else None,
                "p_regional": _arred(g["p_regional"], 4) if "p_regional" in g else None,
                "chuva": _arred(cl[CHUVA], 2), "etp": _arred(cl[ETP], 2),
                "anomalia": segmentos(g["anomalia"].fillna(False).astype(bool)),
                "indicador": segmentos(g["indicador"].fillna(False).astype(bool)),
                "conjuntos": {k: segmentos(conj == k) for k in ["treino", "validacao", "teste"]},
            }
            json.dump(serie, open(os.path.join(out, "data", f"serie_{esc}_{c}.json"), "w"), separators=(",", ":"))
            m_esc["metricas"][c] = {k: metricas(g.loc[conj == k, "vazao"], g.loc[conj == k, "previsto"])
                                    for k in ["treino", "validacao", "teste"]}
            m_esc["pct_anomalo"][c] = _num(100 * g["anomalia"].fillna(False).astype(bool).mean(), 2)
            m_esc["n_eventos"][c] = len(ev_c)
            m_esc["inicio"], m_esc["fim"] = idx[0].strftime("%Y-%m-%d"), idx[-1].strftime("%Y-%m-%d")
        json.dump(eventos, open(os.path.join(out, "data", f"eventos_{esc}.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, separators=(",", ":"))
        if not a.sem_downloads:
            os.makedirs(os.path.join(out, "downloads"), exist_ok=True)
            for arq_d in [info["eventos"], info["sim"]]:
                p = os.path.join(RAIZ, arq_d)
                if os.path.exists(p):
                    shutil.copy(p, os.path.join(out, "downloads"))
                    m_esc["downloads"].append({"arquivo": "downloads/" + os.path.basename(p),
                                               "mb": round(os.path.getsize(p) / 1e6, 1)})
        pdict = dict(parametros)
        try:
            m_esc["limiar"] = float(pdict.get("deteccao: limiar", 0.99))
        except ValueError:
            m_esc["limiar"] = 0.99
        m_esc["rotulo"] = pdict.get("Analise", "")
        meta["escalas"][esc] = m_esc
        print(f"escala {esc}: {len(eventos)} eventos, {sim.estacao.nunique()} estacoes")

    json.dump(meta, open(os.path.join(out, "data", "meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, separators=(",", ":"))
    tot = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs)
    print(f"Site gerado em {out} ({tot / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
