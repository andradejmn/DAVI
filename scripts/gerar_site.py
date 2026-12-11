"""
Gera o site estatico do DAVI (GitHub Pages) a partir das analises salvas.

    python scripts/gerar_site.py            # escreve em _site/
    python -m http.server -d _site 8000     # para ver localmente: http://localhost:8000

Usa as MESMAS funcoes do app (hidroanomalias.clima.ficha, metricas, consistencia
gravada na analise), para o site mostrar exatamente o que o app mostra:
  - dados:    config_roraima.yaml / config_roraima_horario.yaml com raiz = dados/01_hidroclimatico
  - analise:  o .pt mais recente de resultados_roraima/ e resultados_roraima_h/ (lido sem PyTorch)
  - eventos:  eventos_anomalos_D.xlsx / eventos_anomalos_h.xlsx (relatorio com conclusao e justificativa)
Nao precisa de PyTorch: numpy, pandas, scipy, pyyaml, openpyxl.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import math
import os
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "scripts"))

import ler_pt  # noqa: E402
from hidroanomalias.clima import ficha  # noqa: E402
from hidroanomalias.dados import carregar_config, carregar_dados  # noqa: E402
from hidroanomalias.graficos import variaveis_evapo  # noqa: E402
from hidroanomalias.metricas import classificar_nse, metricas_previsao, tabela_metricas  # noqa: E402

ESCALAS = {
    "D": {"nome": "Diária", "config": "config_roraima.yaml", "eventos": "eventos_anomalos_D.xlsx",
          "sim": "simulacao_D.csv"},
    "h": {"nome": "Horária", "config": "config_roraima_horario.yaml", "eventos": "eventos_anomalos_h.xlsx",
          "sim": "simulacao_h.csv"},
}
PASTA_DADOS = "dados/01_hidroclimatico"
MESES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]


# ---------------------------------------------------------------------------
def _arred(v, casas):
    a = np.asarray(v, dtype="float64")
    out = np.round(a, casas).tolist()
    return [None if (x is None or math.isnan(x) or math.isinf(x)) else x for x in out]


def _num(x, casas=4):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else round(x, casas)


def _fmt(v):
    """mesmo formato da ficha do app (pt-BR)."""
    if isinstance(v, (int, np.integer)):
        return f"{v:,}".replace(",", ".")
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "-"
        return f"{v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".") if abs(v) < 1e5 else \
            f"{v:,.0f}".replace(",", ".")
    return str(v)


def _ms(t):
    return int(pd.Timestamp(t).value // 1_000_000)


def segmentos(mask):
    m = np.asarray(mask, bool)
    if not m.any():
        return []
    d = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    ini, fim = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    return [[int(a), int(b)] for a, b in zip(ini, fim)]


def _escrever(caminho, obj):
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))


def simplificar_geojson(gj, casas=4, passo=2, props=("codigo", "nome")):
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
        elif g["type"] == "MultiPolygon":
            coords = [[anel(a) for a in p] for p in g["coordinates"]]
        else:
            coords = g["coordinates"]
        p = f.get("properties") or {}
        feats.append({"type": "Feature", "id": p.get("codigo"),
                      "properties": {k: p.get(k) for k in props if k in p},
                      "geometry": {"type": g["type"], "coordinates": coords}})
    return {"type": "FeatureCollection", "features": feats}


def ler_eventos_excel(arq):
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
            elif isinstance(v, np.integer):
                o[k] = int(v)
            else:
                o[k] = v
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


def analise_mais_recente(pasta, passo):
    """a analise mais recente da pasta (pela data gravada DENTRO do .pt, 'criado_em'; a data do
    arquivo nao serve no GitHub, onde todos os arquivos tem a mesma) com o mesmo passo de tempo."""
    candidatas = []
    for arq in glob.glob(os.path.join(pasta, "*.pt")):
        try:
            a = ler_pt.carregar(arq)
        except Exception as ex:
            print(f"[aviso] nao consegui ler {arq}: {ex}")
            continue
        s = next(iter(a["resultados"].values()))["serie"]
        pa = pd.Series(s.index).diff().median()
        if abs(pa - passo) >= passo / 2:
            print(f"[aviso] {os.path.basename(arq)} e' de outra escala - ignorada")
            continue
        candidatas.append((str(a.get("criado_em") or ""), os.path.getmtime(arq), arq, a))
    if not candidatas:
        return None, None
    candidatas.sort(key=lambda c: (c[0], c[1]), reverse=True)
    if len(candidatas) > 1:
        print("analises encontradas:", [(os.path.basename(c[2]), c[0]) for c in candidatas])
    return candidatas[0][2], candidatas[0][3]


def texto_info(a, rotulo):
    """mesmo texto da aba 'Info do metodo' do app."""
    try:
        from hidroanomalias.metodos import REGISTRO
        txt = REGISTRO[a["metodo_id"]].descrever()
    except Exception:
        txt = a["metodo_id"]
    txt += f"\n\n--- Analise atual: {rotulo} ---\nParametros: {a['parametros']}\nDeteccao: {a['parametros_deteccao']}\n"
    info = a.get("info") or {}
    if "entradas" in info:
        txt += "\nEntradas da rede por estacao:\n" + "\n".join(f"  {c}: {v}" for c, v in info["entradas"].items())
    if "correlacoes" in info:
        txt += "\n\nCorrelacao |r| das variaveis do GEE com log(Q) (selecao do artigo):\n"
        txt += pd.DataFrame(info["correlacoes"]).round(3).to_string()
    if "calibracao_residuo" in info:
        txt += "\n\nCalibracao dos residuos (escala na escala normalizada, nu = graus de liberdade da t):\n"
        for c, cal in info["calibracao_residuo"].items():
            partes = [f"{k}: s={v['escala']:.4f} nu={v['nu']:.0f} n={v['n']}" for k, v in cal.items()
                      if isinstance(v, dict)]
            txt += f"  {c}: " + " | ".join(partes) + "\n"
    for c, it in info.items():
        if isinstance(it, dict) and "epocas_rodadas" in it:
            txt += f"\nTreino {c}: {it['epocas_rodadas']} epocas, {it['segundos']} s, " \
                   f"{it['n_ajuste']} janelas de ajuste / {it['n_validacao']} de validacao"
    return txt


def ficha_json(dados, cod, an_obj):
    f = ficha(dados, cod, an_obj)
    linhas_id = [["Área de drenagem (km²)", _fmt(f["area_km2"])], ["Período com vazão", f["periodo"]],
                 ["Completude da vazão", f"{_fmt(f['completude_vazao_pct'])} %"],
                 ["Montante", ", ".join(f["montantes"]) or "-"], ["Jusante", f["jusante"] or "exutório"]]
    ind = [[k, _fmt(v)] for k, v in f["indices"].items()]
    var = f["variaveis"]
    linhas_var = [[r["variavel"], (f"{_fmt(r['valor'])} {r['unidade']}".strip()), r["descricao"]]
                  for _, r in var.iterrows()] if len(var) else []
    m = f["mensal_mm"]
    mensal = {k: _arred(m[k], 1) for k in m.columns}
    return {"nome": f["nome"], "id": linhas_id, "indices": ind, "variaveis": linhas_var, "mensal": mensal}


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

    meta = {"gerado_em": dt.datetime.now().strftime("%d/%m/%Y %H:%M"), "escalas": {}}
    gj = json.load(open(os.path.join(RAIZ, PASTA_DADOS, "bacias_estacoes.geojson"), encoding="utf-8"))
    _escrever(os.path.join(out, "data", "bacias.geojson"), simplificar_geojson(gj))
    br = os.path.join(RAIZ, "hidroanomalias", "brasil.geojson")
    if os.path.exists(br):
        _escrever(os.path.join(out, "data", "brasil.geojson"),
                  simplificar_geojson(json.load(open(br, encoding="utf-8")), casas=3, passo=1, props=()))

    for esc, inf in ESCALAS.items():
        cfg = carregar_config(os.path.join(RAIZ, inf["config"]), raiz=os.path.join(RAIZ, PASTA_DADOS))
        dados = carregar_dados(cfg, verbose=False)
        from hidroanomalias.dados import passo_frequencia
        passo = passo_frequencia(cfg["frequencia"])
        arq_pt, an = analise_mais_recente(cfg["pasta_resultados"], passo)
        if an is None:
            print(f"[aviso] sem analise salva para a escala {esc} - fora do site")
            continue
        from hidroanomalias.metodos import REGISTRO
        rotulo = f"{REGISTRO[an['metodo_id']].nome} | {an['modo']} | {an['criado_em']}"
        res = {c: SimpleNamespace(serie=r["serie"], eventos=r["eventos"]) for c, r in an["resultados"].items()}
        an_obj = SimpleNamespace(resultados=res)
        det = an["parametros_deteccao"]
        eventos, parametros = ler_eventos_excel(os.path.join(cfg["pasta_resultados"], inf["eventos"]))
        if not meta.get("estacoes"):
            e = dados.estacoes
            meta["estacoes"] = [{"codigo": c, "nome": str(e.loc[c, "nome"]), "rotulo": dados.nome(c),
                                 "ordem": int(e.loc[c, "ordem_montante_jusante"]),
                                 "area_km2": _num(e.loc[c, "area_km2"], 1), "lat": _num(e.loc[c, "lat"], 5),
                                 "lon": _num(e.loc[c, "lon"], 5), "montantes": dados.montantes(c),
                                 "jusante": dados.jusante(c)} for c in dados.codigos]
            meta["chuva"] = dados.variavel_chuva
        evs = variaveis_evapo(dados)
        m = {"nome": inf["nome"], "rotulo": rotulo, "arquivo": os.path.basename(arq_pt),
             "limiar": float(det.get("limiar", 0.99)), "tolerancia": float(det.get("tolerancia_espacial", 0.1)),
             "deteccao": {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in det.items()},
             "parametros": parametros, "evapo": evs, "mapa": {"pct": {}, "p99": {}}, "fichas": {},
             "metricas": [], "perda": {}, "mensal": {}, "consistencia": {}, "downloads": []}

        for c in dados.codigos:
            if c not in res:
                continue
            s = res[c].serie
            cl = dados.clima.get(c, pd.DataFrame(index=s.index)).reindex(s.index)
            conj = s["conjunto"].fillna("")
            ev_pt = res[c].eventos
            serie = {
                "t0": s.index[0].strftime("%Y-%m-%dT%H:%M:%S"),
                "passo_h": (s.index[1] - s.index[0]).total_seconds() / 3600, "n": len(s),
                "vazao": _arred(s["vazao"], 2), "previsto": _arred(s["previsto"], 2),
                "lo": _arred(s["lo"], 2), "hi": _arred(s["hi"], 2), "q_ref": _arred(s["q_ref"], 2),
                "p": _arred(s["p_anomalia"], 5), "p_metodo": _arred(s["p_metodo"], 5),
                "p_espacial": _arred(s["p_espacial"], 5), "p_regras": _arred(s["p_regras"], 5),
                "p_regional": _arred(s["p_regional"], 5),
                "chuva": _arred(cl[dados.variavel_chuva], 3) if dados.variavel_chuva in cl else None,
                "evapo": {v: _arred(cl[v], 3) for v in evs if v in cl},
                "anomalia": segmentos(s["anomalia"].fillna(False).astype(bool) & s["vazao"].notna()),
                "indicador": segmentos(s["indicador"].fillna(False).astype(bool) & s["vazao"].notna())
                if "indicador" in s else [],
                "conjuntos": {k: segmentos(conj == k) for k in ["treino", "validacao", "teste"]},
                "eventos": [[_ms(r["inicio"]), _ms(r["fim"])] for _, r in ev_pt.iterrows()],
            }
            _escrever(os.path.join(out, "data", f"serie_{esc}_{c}.json"), serie)
            # mapa (mesmas metricas do app)
            m["mapa"]["pct"][c] = _num(100 * s["anomalia"].mean(), 3)
            m["mapa"]["p99"][c] = _num(s["p_anomalia"].quantile(0.99), 4)
            # ficha da bacia (clima.ficha do app)
            m["fichas"][c] = ficha_json(dados, c, an_obj)
            # metricas por conjunto (aba Desempenho do app)
            for cj in ["treino", "validacao", "teste"]:
                sj = s[s["conjunto"] == cj]
                if not len(sj):
                    continue
                mt = metricas_previsao(sj["vazao"], sj["previsto"])
                m["metricas"].append({"Estacao": c, "Conjunto": cj, **{k: _num(v, 4) for k, v in mt.items()},
                                      "Classe NSE": classificar_nse(mt["NSE"])})
            h = (an.get("info") or {}).get(c, {})
            if isinstance(h, dict) and "historico" in h:
                m["perda"][c] = {k: _arred(v, 6) for k, v in h["historico"].items()}
            # series mensais e climatologia (aba Chuva e vazao mensais do app)
            q = dados.vazao[c]
            pm = dados.clima[c][dados.variavel_chuva].resample("MS").sum(min_count=1) if c in dados.clima else None
            qm = q.resample("MS").mean()
            limpa = s["vazao"].where(~s["anomalia"].astype(bool)).resample("MS").mean()
            pct = 100 * s["anomalia"].astype(float).where(s["vazao"].notna()).resample("MS").mean()
            meses_idx = qm.index.union(pct.index)
            pctm = 100 * s["anomalia"].astype(float).where(s["vazao"].notna())
            m["mensal"][c] = {
                "meses": [d.strftime("%Y-%m-01") for d in meses_idx],
                "chuva": _arred(pm.reindex(meses_idx), 1) if pm is not None else None,
                "vazao": _arred(qm.reindex(meses_idx), 2), "vazao_limpa": _arred(limpa.reindex(meses_idx), 2),
                "pct": _arred(pct.reindex(meses_idx), 2),
                "clim_chuva": _arred(pm.groupby(pm.index.month).mean().reindex(range(1, 13)), 1) if pm is not None else None,
                "clim_vazao": _arred(q.groupby(q.index.month).mean().reindex(range(1, 13)), 2),
                "clim_pct": _arred(pctm.groupby(pctm.index.month).mean().reindex(range(1, 13)), 2)}

        # resumo no periodo de teste (tabela abaixo do mapa no app)
        tab = tabela_metricas(res, "teste")
        tab.insert(1, "Nome", [str(dados.estacoes.loc[c, "nome"]) for c in tab["Estacao"]])
        tab.insert(2, "Area (km2)", [round(float(dados.estacoes.loc[c, "area_km2"])) for c in tab["Estacao"]])
        m["resumo"] = {"colunas": list(tab.columns),
                       "linhas": [[(_num(v, 4) if isinstance(v, (float, np.floating)) else
                                    int(v) if isinstance(v, np.integer) else v) for v in row]
                                  for row in tab.itertuples(index=False, name=None)]}
        # consistencia montante-jusante gravada na analise
        for cj, r in (an.get("consistencia") or {}).items():
            if r is None or cj not in res:
                continue
            r = r.reindex(res[cj].serie.index)
            m["consistencia"][cj] = {"montantes": list(r.attrs.get("montantes", [])),
                                     "defasagem": int(r.attrs.get("defasagem", 0)),
                                     "tolerancia": float(r.attrs.get("tolerancia", m["tolerancia"]))}
            _escrever(os.path.join(out, "data", f"cons_{esc}_{cj}.json"),
                      {k: _arred(r[k], 4 if k in ("razao", "p_violacao") else 2)
                       for k in ["q_jusante", "q_montante", "razao", "p_violacao"]})
        m["info"] = texto_info(an, rotulo)
        idx0 = next(iter(res.values())).serie.index
        m["inicio"], m["fim"] = idx0[0].strftime("%Y-%m-%d"), idx0[-1].strftime("%Y-%m-%d")
        _escrever(os.path.join(out, "data", f"eventos_{esc}.json"), eventos)
        if not a.sem_downloads:
            os.makedirs(os.path.join(out, "downloads"), exist_ok=True)
            for nome in [inf["eventos"], inf["sim"]]:
                p = os.path.join(cfg["pasta_resultados"], nome)
                if os.path.exists(p):
                    shutil.copy(p, os.path.join(out, "downloads"))
                    m["downloads"].append({"arquivo": "downloads/" + nome, "mb": round(os.path.getsize(p) / 1e6, 1)})
        meta["escalas"][esc] = m
        print(f"escala {esc}: {os.path.basename(arq_pt)} | {len(eventos)} eventos no relatorio | "
              f"{sum(len(r.eventos) for r in res.values())} regioes na analise")

    # bacias aninhadas: as maiores primeiro (desenhadas por baixo), senao a maior cobre as menores no mapa
    area = {e["codigo"]: e["area_km2"] or 0 for e in meta.get("estacoes", [])}
    gjs = simplificar_geojson(gj)
    gjs["features"].sort(key=lambda f: -area.get(f["id"], 0))
    _escrever(os.path.join(out, "data", "bacias.geojson"), gjs)
    _escrever(os.path.join(out, "data", "meta.json"), meta)
    tot = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs)
    print(f"Site gerado em {out} ({tot / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
