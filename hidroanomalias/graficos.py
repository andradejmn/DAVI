"""
Figuras (plotly) usadas pelo app e pelo notebook.

Paleta: categoricas na ordem fixa azul, laranja, aqua, violeta (validada para
daltonismo); magnitudes (probabilidade, % anomalo) em rampa sequencial azul.
Nenhum grafico usa dois eixos y: grandezas diferentes ficam em paineis
empilhados com o eixo x compartilhado.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---- tokens ------------------------------------------------------------------
SUPERFICIE = "#fcfcfb"
TINTA = "#0b0b0b"
TINTA_2 = "#52514e"
APAGADO = "#898781"
GRADE = "#e1e0d9"
EIXO = "#c3c2b7"
AZUL, LARANJA, AQUA, VIOLETA, AMARELO = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#eda100"
FAIXA = "rgba(42,120,214,0.16)"
SOMBRA_EVENTO = "rgba(235,104,52,0.13)"
RAMPA_AZUL = [[0.0, "#f0efec"], [0.12, "#cde2fb"], [0.3, "#9ec5f4"], [0.5, "#5598e7"],
              [0.7, "#2a78d6"], [0.85, "#1c5cab"], [1.0, "#0d366b"]]

LAYOUT_BASE = dict(
    paper_bgcolor=SUPERFICIE, plot_bgcolor=SUPERFICIE,
    font=dict(family="Inter, system-ui, -apple-system, Segoe UI, sans-serif", color=TINTA, size=12),
    margin=dict(l=60, r=20, t=50, b=40), hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
    hoverlabel=dict(bgcolor="white", font_color=TINTA),
)


def _estilo(fig: go.Figure, titulo: str = "", altura: int = 500, topo: int = 105) -> go.Figure:
    base = dict(LAYOUT_BASE)
    base["margin"] = dict(l=60, r=20, t=topo, b=40)
    area = max(altura - topo - 40, 100)
    base["legend"] = dict(orientation="h", yanchor="bottom", y=1 + 34 / area, x=0, bgcolor="rgba(0,0,0,0)",
                          font=dict(size=11))
    fig.update_layout(**base, height=altura,
                      title=dict(text=titulo, x=0.005, xanchor="left", y=0.995, yanchor="top", font=dict(size=15)))
    fig.update_xaxes(showgrid=False, linecolor=EIXO, tickcolor=EIXO, tickfont_color=TINTA_2, zeroline=False)
    fig.update_yaxes(gridcolor=GRADE, linecolor=EIXO, tickfont_color=TINTA_2, zeroline=False,
                     title_font=dict(size=11, color=TINTA_2))
    return fig


def vazio(msg: str = "Treine um modelo ou carregue uma analise salva.", altura=400) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=msg, showarrow=False, font=dict(color=APAGADO, size=14), x=0.5, y=0.5,
                       xref="paper", yref="paper")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _estilo(fig, altura=altura)


def _faixa(idx, lo, hi):
    """Poligono da faixa lo-hi desenhado so' nos trechos continuos (nao atravessa falhas)."""
    ok = np.isfinite(lo) & np.isfinite(hi)
    xs, ys = [], []
    i, n = 0, len(ok)
    while i < n:
        if ok[i]:
            j = i
            while j < n and ok[j]:
                j += 1
            seg = slice(i, j)
            xs += list(idx[seg]) + list(idx[seg][::-1]) + [None]
            ys += list(hi[seg]) + list(lo[seg][::-1]) + [None]
            i = j
        else:
            i += 1
    return xs, ys


def _faixa_y(series, x_range, margem=0.08):
    """[min, max] dos valores dentro da janela de tempo (para o eixo y acompanhar o zoom)."""
    if x_range is None:
        return None
    a, b = pd.Timestamp(x_range[0]), pd.Timestamp(x_range[1])
    vals = [v.loc[a:b].values for v in series if v is not None and len(v)]
    vals = np.concatenate(vals) if vals else np.array([])
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return None
    lo, hi = float(vals.min()), float(vals.max())
    pad = (hi - lo) * margem or abs(hi) * 0.1 or 1.0
    return [max(lo - pad, 0) if lo >= 0 else lo - pad, hi + pad]


def surpresa(p):
    """-log10(1-p), limitado a 4 (p >= 0.9999)."""
    p = np.clip(np.asarray(p, float), 0, 1 - 1e-4)
    return -np.log10(1 - p)


def _scatter(n):
    return go.Scattergl if n > 20000 else go.Scatter


# =============================================================================
# Mapa
# =============================================================================
def _tem_map():
    return hasattr(go, "Scattermap") and hasattr(go, "Choroplethmap")


def _tamanhos(e, foco):
    a = e["area_km2"].astype(float)
    if a.notna().all() and a.max() > 0:
        return list(10 + 14 * np.sqrt(a / a.max()))
    return [16 if c == foco else 12 for c in e.index]


_BRASIL = None


def contorno_brasil() -> Optional[dict]:
    """Contorno do Brasil (Natural Earth 1:110m, dominio publico), embutido no pacote."""
    global _BRASIL
    if _BRASIL is None:
        import json
        import os
        cam = os.path.join(os.path.dirname(__file__), "brasil.geojson")
        _BRASIL = json.load(open(cam)) if os.path.exists(cam) else {}
    return _BRASIL or None


FUNDOS = {
    "satelite": "Imagem de satelite (Esri World Imagery)",
    "claro": "Mapa claro (CARTO)",
    "osm": "OpenStreetMap",
    "nenhum": "Sem fundo (so' contorno do Brasil)",
}


def mapa(dados, analise=None, foco: Optional[str] = None, metrica: str = "pct", fundo: str = "satelite",
         enquadre: str = "bacias") -> go.Figure:
    e = dados.estacoes.loc[[c for c in dados.codigos if c in dados.estacoes.index]]
    valores = {}
    if analise is not None:
        for c, r in analise.resultados.items():
            s = r.serie
            valores[c] = 100 * s["anomalia"].mean() if metrica == "pct" else float(s["p_anomalia"].quantile(0.99))
    rotulo_valor = "% do tempo anomalo" if metrica == "pct" else "p99 da probabilidade"
    novo = _tem_map()
    Choro = go.Choroplethmap if novo else go.Choroplethmapbox
    Pontos = go.Scattermap if novo else go.Scattermapbox
    fig = go.Figure()

    if dados.bacias is not None:
        cods = [f["properties"]["codigo"] for f in dados.bacias["features"]]
        z = [valores.get(c, np.nan) for c in cods]
        tem_z = any(np.isfinite(v) for v in z)
        nomes = [dados.nome(c) if c in dados.estacoes.index else c for c in cods]
        fig.add_trace(Choro(
            geojson=dados.bacias, locations=cods, featureidkey="properties.codigo",
            z=[v if np.isfinite(v) else 0 for v in z] if tem_z else [0] * len(cods),
            colorscale=RAMPA_AZUL if tem_z else [[0, "#cde2fb"], [1, "#cde2fb"]],
            zmin=0, zmax=max([v for v in z if np.isfinite(v)] + [1e-6]) if tem_z else 1,
            marker_opacity=0.6 if fundo == "satelite" else 0.85, marker_line_width=1.5, marker_line_color="white",
            showscale=tem_z, colorbar=dict(title=dict(text=rotulo_valor, side="right"), thickness=12, len=0.6),
            customdata=cods, text=nomes,
            hovertemplate="<b>%{text}</b><br>" + rotulo_valor + ": %{z:.2f}<br><i>clique para a ficha climatica</i>"
                          "<extra>bacia</extra>",
            name="bacias"))

    # ligacoes montante -> jusante
    lat_l, lon_l = [], []
    for c in e.index:
        j = e.loc[c, "codigo_jusante"]
        if j in e.index:
            lat_l += [e.loc[c, "lat"], e.loc[j, "lat"], None]
            lon_l += [e.loc[c, "lon"], e.loc[j, "lon"], None]
    if lat_l:
        fig.add_trace(Pontos(lat=lat_l, lon=lon_l, mode="lines", line=dict(width=2.5, color=AZUL),
                             hoverinfo="skip", name="montante -> jusante"))
    sem_bacias = dados.bacias is None and len(valores) > 0
    cores = [valores.get(c, 0) for c in e.index] if sem_bacias else [LARANJA if c == foco else TINTA for c in e.index]
    txt = []
    for c in e.index:
        v = valores.get(c)
        a = e.loc[c, "area_km2"]
        txt.append(f"<b>{dados.nome(c)}</b><br>area: {a:,.0f} km2" + (f"<br>{rotulo_valor}: {v:.2f}" if v is not None else "")
                   + (f"<br>jusante: {e.loc[c, 'codigo_jusante']}" if e.loc[c, "codigo_jusante"] else "<br>exutorio"))
    if foco in e.index:  # anel laranja marcando a estacao foco
        fig.add_trace(Pontos(lat=[e.loc[foco, "lat"]], lon=[e.loc[foco, "lon"]], mode="markers",
                             marker=dict(size=max(_tamanhos(e, foco)) + 10, color=LARANJA, opacity=0.35),
                             hoverinfo="skip", name="estacao foco"))
    fig.add_trace(Pontos(lat=e["lat"], lon=e["lon"], mode="markers", hoverinfo="skip", showlegend=False,
                         marker=dict(size=[t + 5 for t in _tamanhos(e, foco)], color="white")))
    fig.add_trace(Pontos(lat=e["lat"], lon=e["lon"], mode="markers+text", text=list(e.index),
                         textposition="top right",
                         textfont=dict(size=12, color="white" if fundo == "satelite" else TINTA),
                         marker=dict(size=_tamanhos(e, foco), color=cores,
                                     **(dict(colorscale=RAMPA_AZUL, cmin=0, showscale=True,
                                             colorbar=dict(title=dict(text=rotulo_valor, side="right"),
                                                           thickness=12, len=0.6)) if sem_bacias else {})),
                         customdata=list(e.index), hovertext=txt, hovertemplate="%{hovertext}<extra></extra>",
                         name="estacoes"))
    lats, lons = list(e["lat"]), list(e["lon"])
    if dados.bacias is not None:  # enquadra pelos poligonos
        for ft in dados.bacias["features"]:
            g = ft["geometry"]
            aneis = g["coordinates"] if g["type"] == "Polygon" else [r for pol in g["coordinates"] for r in pol]
            for r in aneis:
                lons += [pt[0] for pt in r[::10]]
                lats += [pt[1] for pt in r[::10]]
    lat0, lon0 = (min(lats) + max(lats)) / 2, (min(lons) + max(lons)) / 2
    ext_lon, ext_lat = max(max(lons) - min(lons), 0.02), max(max(lats) - min(lats), 0.02)
    # zoom web-mercator: largura do mundo = 512 * 2^zoom px (alvo ~1000 x 440 px)
    zoom = float(np.clip(min(np.log2(600 * 360 / (ext_lon * 512)), np.log2(470 * 360 / (ext_lat * 512))) - 0.1, 1, 13))
    if enquadre == "brasil":
        lat0, lon0, zoom = -14.5, -53.0, 2.4
    camadas = []
    estilo = {"satelite": "white-bg", "claro": "carto-positron", "osm": "open-street-map", "nenhum": "white-bg"}[fundo]
    if fundo == "satelite":
        camadas.append(dict(below="traces", sourcetype="raster",
                            sourceattribution="Esri, Maxar, Earthstar Geographics, GIS User Community",
                            source=["https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/"
                                    "MapServer/tile/{z}/{y}/{x}"]))
    br = contorno_brasil()
    if br:
        camadas.append(dict(below="traces", sourcetype="geojson", source=br, type="line",
                            color="#ffffff" if fundo == "satelite" else TINTA_2, line=dict(width=1.6)))
    estilo_mapa = dict(style=estilo if novo else ("open-street-map" if estilo == "carto-positron" else estilo),
                       center=dict(lat=lat0, lon=lon0), zoom=zoom, layers=camadas)
    fig.update_layout(**{("map" if novo else "mapbox"): estilo_mapa})
    fig.update_layout(paper_bgcolor=SUPERFICIE, margin=dict(l=0, r=0, t=40, b=0), height=600,
                      uirevision=f"{fundo}-{enquadre}",
                      title=dict(text=("Estacoes e bacias" if dados.bacias is not None else
                                      "Estacoes (centroides; tamanho ~ area) - sem poligonos de bacia no config")
                                     + (f" - {rotulo_valor}" if valores else ""), x=0.01),
                      legend=dict(orientation="h", y=1.0, x=0.0), font=LAYOUT_BASE["font"])
    return fig


def grafico_ficha(info: dict) -> go.Figure:
    m = info["mensal_mm"]
    fig = go.Figure()
    if "chuva" in m:
        fig.add_trace(go.Bar(x=m.index, y=m["chuva"], marker_color=AQUA, marker_line_width=0, name="chuva",
                             hovertemplate="%{y:.0f} mm"))
    if "ETP" in m:
        fig.add_trace(go.Scatter(x=m.index, y=m["ETP"], mode="lines+markers", line=dict(color=LARANJA, width=2),
                                 marker=dict(size=8), name="ETP", hovertemplate="%{y:.0f} mm"))
    if "vazao (lamina)" in m:
        fig.add_trace(go.Scatter(x=m.index, y=m["vazao (lamina)"], mode="lines+markers",
                                 line=dict(color=AZUL, width=2), marker=dict(size=8), name="vazao (lamina)",
                                 hovertemplate="%{y:.0f} mm"))
    _estilo(fig, "Regime mensal medio (mm/mes)", 300, topo=75)
    fig.update_layout(margin=dict(l=45, r=10, t=75, b=30))
    return fig


# =============================================================================
# Serie temporal
# =============================================================================
def serie(dados, analise, cod: str, x_range=None, mostrar_gabarito: bool = True) -> go.Figure:
    if analise is None or cod not in analise.resultados:
        return vazio("Sem resultado para esta estacao. Treine incluindo-a ou escolha outra.", 650)
    r = analise.resultados[cod]
    s = r.serie
    S = _scatter(len(s))
    lim = analise.parametros_deteccao["limiar"]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.17, 0.53, 0.30],
                        subplot_titles=("Chuva (GEE)", "Vazao", "Probabilidade de anomalia"))
    ch = dados.variavel_chuva
    if ch and cod in dados.clima:
        p = dados.clima[cod][ch].reindex(s.index)
        fig.add_trace(go.Bar(x=p.index, y=p.values, marker_color=AQUA, marker_line_width=0, name=f"chuva ({ch})",
                             hovertemplate="%{y:.1f} mm"), 1, 1)
        fig.update_yaxes(autorange="reversed", title_text="mm", row=1, col=1)
    # faixa de tolerancia
    bx, by = _faixa(s.index, s["lo"].values, s["hi"].values)
    fig.add_trace(go.Scatter(x=bx, y=by, mode="lines", line=dict(width=0), fill="toself", fillcolor=FAIXA,
                             name=f"faixa {lim:.1%}", hoverinfo="skip"), 2, 1)
    fig.add_trace(S(x=s.index, y=s["previsto"], mode="lines", line=dict(width=1.6, color=AZUL), name="previsto",
                    hovertemplate="%{y:.2f}"), 2, 1)
    if "q_ref" in s and s["q_ref"].notna().any():
        fig.add_trace(S(x=s.index, y=s["q_ref"], mode="lines", line=dict(width=1.3, color=AQUA, dash="dash"),
                        name="esperado pelas vizinhas", hovertemplate="vizinhas %{y:.2f}"), 2, 1)
    fig.add_trace(S(x=s.index, y=s["vazao"], mode="lines", line=dict(width=1.1, color=TINTA), name="observado",
                    hovertemplate="%{y:.2f}"), 2, 1)
    an = s[s["anomalia"] & s["vazao"].notna()]
    fig.add_trace(S(x=an.index, y=an["vazao"], mode="markers", name="sinalizado",
                    marker=dict(size=8, color=LARANJA, line=dict(width=1.5, color=SUPERFICIE)),
                    customdata=an["p_anomalia"], hovertemplate="p=%{customdata:.3f}"), 2, 1)
    if mostrar_gabarito and "gabarito" in s and s["gabarito"].fillna(False).astype(bool).any():
        g = s[s["gabarito"].fillna(False).astype(bool)]
        fig.add_trace(S(x=g.index, y=g["vazao"], mode="markers", name="anomalia injetada (gabarito)",
                        marker=dict(size=8, symbol="x-thin", color=VIOLETA, line=dict(width=1.5, color=VIOLETA)),
                        hoverinfo="skip"), 2, 1)
    if "indicador" not in s:
        expr = dados.cfg["vazao"].get("indicador_suspeito")
        di = getattr(dados, "indicadores", {}).get(cod)
        if expr and di is not None:
            s = s.assign(indicador=di.reindex(s.index).eval(expr).fillna(False).astype(bool))
    if "indicador" in s and s["indicador"].any():
        ind = s[s["indicador"] & s["vazao"].notna()]
        fig.add_trace(S(x=ind.index, y=ind["vazao"], mode="markers", name="indicador de qualidade da fonte",
                        marker=dict(size=9, symbol="diamond-open", color=VIOLETA, line=dict(width=1.5, color=VIOLETA)),
                        hoverinfo="skip"), 2, 1)
    fig.update_yaxes(title_text="m3/s", row=2, col=1,
                     range=_faixa_y([s["vazao"], s["previsto"]], x_range))
    # probabilidades
    # p = 1 - valor-p: em condicoes normais e' ~uniforme entre 0 e 1, so' a cauda importa.
    # Por isso o eixo e' a "surpresa" -log10(1-p): 1 -> p=0.9, 2 -> 0.99, 3 -> 0.999 ...
    for col, cor, nome, w in [("p_metodo", AZUL, "metodo", 1.0), ("p_espacial", AQUA, "montante/jusante", 1.0),
                              ("p_regras", VIOLETA, "regras", 1.0), ("p_regional", AMARELO, "vizinhas", 1.0),
                              ("p_anomalia", LARANJA, "final", 1.8)]:
        if col in s and s[col].notna().any() and (s[col].fillna(0) > 0).any():
            fig.add_trace(S(x=s.index, y=surpresa(s[col]), mode="lines", line=dict(width=w, color=cor),
                            name=f"p {nome}", customdata=s[col], hovertemplate="p=%{customdata:.4f}",
                            legendgroup="p"), 3, 1)
    fig.add_hline(y=float(surpresa(lim)), line=dict(color=APAGADO, dash="dash", width=1), row=3, col=1,
                  annotation_text=f"limiar {lim}", annotation_font_color=APAGADO, annotation_position="top left")
    fig.update_yaxes(range=[0, 4.1], tickvals=[0, 1, 2, 3, 4], ticktext=["0", "0.9", "0.99", "0.999", "0.9999"],
                     title_text="p (escala de surpresa)", row=3, col=1)
    # regioes anomalas (sombreadas)
    ev = r.eventos
    if x_range is not None and len(ev):
        a, b = pd.Timestamp(x_range[0]), pd.Timestamp(x_range[1])
        ev = ev[(ev["fim"] >= a) & (ev["inicio"] <= b)]
    passo = s.index[1] - s.index[0] if len(s) > 1 else pd.Timedelta(days=1)
    for _, e in ev.head(400).iterrows():
        for row in (2, 3):
            fig.add_vrect(x0=e["inicio"] - passo / 2, x1=e["fim"] + passo / 2, fillcolor=SOMBRA_EVENTO,
                          line_width=0, layer="below", row=row, col=1)
    if x_range is None:
        teste = s[s["conjunto"] == "teste"]
        if len(teste):
            x_range = [teste.index.min(), teste.index.max()]
    if x_range is not None:
        fig.update_xaxes(range=list(x_range))
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.05), row=3, col=1)
    _estilo(fig, f"{dados.nome(cod)} - {analise.rotulo}", 760, topo=125)
    for ann in fig.layout.annotations[:3]:
        ann.update(x=0, xanchor="left", font=dict(size=11, color=TINTA_2))
    return fig


# =============================================================================
# Todas as estacoes empilhadas
# =============================================================================
CAMADAS = {
    "anomalias": "Anomalias encontradas",
    "previsto": "Vazao prevista (LSTM)",
    "referencia": "Esperado pelas vizinhas",
    "chuva": "Chuva",
    "evapo": "Evapotranspiracao",
    "indicador": "Indicador de qualidade da fonte",
}


def variaveis_evapo(dados) -> List[str]:
    from .clima import _tipo
    cols = sorted(set().union(*[set(c.columns) for c in dados.clima.values()])) if dados.clima else []
    ev = [c for c in cols if _tipo(c)[0] in ("etp", "evap")]
    # FAO-56 primeiro (a mais fisica), depois as demais
    return sorted(ev, key=lambda c: (0 if "fao" in c.lower() else 1 if "etp" in c.lower() else 2, c))


def todas_estacoes(dados, analise, codigos: List[str], camadas: List[str], var_evapo: Optional[str] = None,
                   x_range=None) -> go.Figure:
    """Uma faixa de vazao por estacao (+ faixa de chuva/evapo em mm, se ligada), eixo x compartilhado."""
    codigos = [c for c in codigos if c in dados.vazao]
    if not codigos:
        return vazio("Selecione ao menos uma estacao na barra lateral.")
    camadas = set(camadas or [])
    com_clima = bool({"chuva", "evapo"} & camadas) and bool(dados.clima)
    linhas_por = 2 if com_clima else 1
    alturas = []
    titulos = []
    for c in codigos:
        alturas += [0.72, 0.28] if com_clima else [1.0]
        titulos += [f"{dados.nome(c)} - vazao (m3/s)"] + (["chuva / evapo (mm por dia)"] if com_clima else [])
    n = len(alturas)
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.035 if n <= 4 else 0.018,
                        row_heights=alturas, subplot_titles=titulos)
    leg = set()

    def mostrar(chave):
        if chave in leg:
            return False
        leg.add(chave)
        return True

    for k, c in enumerate(codigos):
        r = 1 + k * linhas_por
        q = dados.vazao[c]
        S = _scatter(len(q))
        res = analise.resultados.get(c) if analise is not None else None
        if "previsto" in camadas and res is not None:
            bx, by = _faixa(res.serie.index, res.serie["lo"].values, res.serie["hi"].values)
            fig.add_trace(go.Scatter(x=bx, y=by, mode="lines", line=dict(width=0), fill="toself", fillcolor=FAIXA,
                                     name="faixa de tolerancia", legendgroup="faixa", showlegend=mostrar("faixa"),
                                     hoverinfo="skip"), r, 1)
            fig.add_trace(S(x=res.serie.index, y=res.serie["previsto"], mode="lines", line=dict(color=AZUL, width=1.3),
                            name="previsto (LSTM)", legendgroup="prev", showlegend=mostrar("prev"),
                            hovertemplate="prev %{y:.1f}"), r, 1)
        if "referencia" in camadas and res is not None and "q_ref" in res.serie:
            fig.add_trace(S(x=res.serie.index, y=res.serie["q_ref"], mode="lines",
                            line=dict(color=AQUA, width=1.3, dash="dash"), name="esperado pelas vizinhas",
                            legendgroup="ref", showlegend=mostrar("ref"), hovertemplate="vizinhas %{y:.1f}"), r, 1)
        fig.add_trace(S(x=q.index, y=q.values, mode="lines", line=dict(color=TINTA, width=1.1), name="vazao observada",
                        legendgroup="obs", showlegend=mostrar("obs"), hovertemplate=f"{c}: %{{y:.1f}} m3/s"), r, 1)
        if "anomalias" in camadas and res is not None:
            s = res.serie
            an = s[s["anomalia"] & s["vazao"].notna()]
            fig.add_trace(S(x=an.index, y=an["vazao"], mode="markers", name="anomalia encontrada",
                            marker=dict(size=7, color=LARANJA, line=dict(width=1.2, color=SUPERFICIE)),
                            legendgroup="an", showlegend=mostrar("an"), customdata=an["p_anomalia"],
                            hovertemplate="anomalia p=%{customdata:.3f}"), r, 1)
            ev = res.eventos
            if x_range is not None and len(ev):
                ev = ev[(ev["fim"] >= pd.Timestamp(x_range[0])) & (ev["inicio"] <= pd.Timestamp(x_range[1]))]
            passo = s.index[1] - s.index[0] if len(s) > 1 else pd.Timedelta(days=1)
            for _, e in ev.head(300).iterrows():
                for rr in range(r, r + linhas_por):
                    fig.add_vrect(x0=e["inicio"] - passo / 2, x1=e["fim"] + passo / 2, fillcolor=SOMBRA_EVENTO,
                                  line_width=0, layer="below", row=rr, col=1)
        if "indicador" in camadas:
            expr = dados.cfg["vazao"].get("indicador_suspeito")
            di = getattr(dados, "indicadores", {}).get(c)
            if expr and di is not None:
                ind = di.reindex(q.index).eval(expr).fillna(False).astype(bool) & q.notna()
                if ind.any():
                    fig.add_trace(S(x=q.index[ind], y=q[ind], mode="markers", name="indicador da fonte (ANA)",
                                    marker=dict(size=8, symbol="diamond-open", color=VIOLETA,
                                                line=dict(width=1.4, color=VIOLETA)),
                                    legendgroup="ind", showlegend=mostrar("ind"), hoverinfo="skip"), r, 1)
        fig.update_yaxes(title_text="m3/s", row=r, col=1, range=_faixa_y([q], x_range))
        if com_clima and c in dados.clima:
            cl = dados.clima[c]
            # em escala horaria, mostra totais diarios (mais legivel)
            def dia(col):
                v = cl[col]
                from .dados import passo_frequencia
                return v.resample("D").sum(min_count=1) if passo_frequencia(dados.freq) < pd.Timedelta(days=1) else v
            if "chuva" in camadas and dados.variavel_chuva in cl:
                p = dia(dados.variavel_chuva)
                fig.add_trace(go.Bar(x=p.index, y=p.values, marker_color=AQUA, marker_line_width=0,
                                     name=f"chuva ({dados.variavel_chuva})", legendgroup="chuva",
                                     showlegend=mostrar("chuva"), hovertemplate="chuva %{y:.1f} mm"), r + 1, 1)
            if "evapo" in camadas and var_evapo and var_evapo in cl:
                e_ = dia(var_evapo)
                fig.add_trace(go.Scatter(x=e_.index, y=e_.values, mode="lines", line=dict(color=VIOLETA, width=1.4),
                                         name=f"evapo ({var_evapo})", legendgroup="evapo", showlegend=mostrar("evapo"),
                                         hovertemplate="evapo %{y:.2f} mm"), r + 1, 1)
            fig.update_yaxes(title_text="mm", row=r + 1, col=1)
    if x_range is not None:
        fig.update_xaxes(range=list(x_range))
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.035), row=n, col=1)
    altura = 120 + sum(270 if a > 0.5 else 110 for a in alturas)
    _estilo(fig, "Todas as estacoes (montante -> jusante) - zoom e arraste valem para todas", altura, topo=110)
    fig.update_layout(bargap=0, hovermode="x unified")
    for ann in fig.layout.annotations[:n]:
        ann.update(x=0, xanchor="left", font=dict(size=11, color=TINTA_2))
    return fig


CORES_ESTACOES = [AZUL, LARANJA, AQUA, AMARELO, VIOLETA, "#e87ba4", "#008300", "#e34948"]


def vazoes_sobrepostas(dados, analise, codigos: List[str], camadas: List[str], var_evapo: Optional[str] = None,
                       x_range=None, unidade: str = "m3s") -> go.Figure:
    """As vazoes de todas as estacoes no MESMO grafico (uma serie balisa a outra).
    unidade='especifica' divide pela area (L/s/km2) e deixa as estacoes na mesma escala."""
    codigos = [c for c in codigos if c in dados.vazao]
    if not codigos:
        return vazio("Selecione ao menos uma estacao na barra lateral.")
    camadas = set(camadas or [])
    com_clima = bool({"chuva", "evapo"} & camadas) and bool(dados.clima)
    fig = make_subplots(rows=2 if com_clima else 1, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        row_heights=[0.75, 0.25] if com_clima else [1.0])
    area = dados.estacoes["area_km2"].astype(float) if "area_km2" in dados.estacoes else None
    especifica = unidade == "especifica" and area is not None and area.reindex(codigos).notna().all()
    rot_un = "L/s/km2" if especifica else "m3/s"
    visiveis = []
    for k, c in enumerate(codigos):
        cor = CORES_ESTACOES[k % len(CORES_ESTACOES)]
        fator = 1000.0 / float(area[c]) if especifica else 1.0
        q = dados.vazao[c] * fator
        visiveis.append(q)
        S = _scatter(len(q))
        res = analise.resultados.get(c) if analise is not None else None
        nome = dados.nome(c)
        if "previsto" in camadas and res is not None:
            fig.add_trace(S(x=res.serie.index, y=res.serie["previsto"] * fator, mode="lines",
                            line=dict(color=cor, width=1, dash="dot"), name=f"{c} previsto",
                            legendgroup=c, hovertemplate=f"{c} prev %{{y:.1f}}"), 1, 1)
        if "referencia" in camadas and res is not None and "q_ref" in res.serie:
            fig.add_trace(S(x=res.serie.index, y=res.serie["q_ref"] * fator, mode="lines",
                            line=dict(color=cor, width=1.1, dash="dash"), name=f"{c} esperado pelas vizinhas",
                            legendgroup=c, showlegend=False, hovertemplate=f"{c} vizinhas %{{y:.1f}}"), 1, 1)
        fig.add_trace(S(x=q.index, y=q.values, mode="lines", line=dict(color=cor, width=1.6), name=nome,
                        legendgroup=c, hovertemplate=f"{c}: %{{y:.1f}} {rot_un}"), 1, 1)
        if "anomalias" in camadas and res is not None:
            s = res.serie
            an = s[s["anomalia"] & s["vazao"].notna()]
            fig.add_trace(S(x=an.index, y=an["vazao"] * fator, mode="markers", name=f"{c} anomalia",
                            marker=dict(size=9, color=cor, line=dict(width=1.6, color=TINTA)),
                            legendgroup=c, showlegend=False, customdata=an["p_anomalia"],
                            hovertemplate=f"<b>{c} ANOMALIA</b> p=%{{customdata:.3f}}"), 1, 1)
        if "indicador" in camadas:
            expr = dados.cfg["vazao"].get("indicador_suspeito")
            di = getattr(dados, "indicadores", {}).get(c)
            if expr and di is not None:
                ind = di.reindex(dados.vazao[c].index).eval(expr).fillna(False).astype(bool) & q.notna()
                if ind.any():
                    fig.add_trace(S(x=q.index[ind], y=q[ind], mode="markers", name=f"{c} indicador ANA",
                                    marker=dict(size=10, symbol="diamond-open", color=cor, line=dict(width=1.6, color=cor)),
                                    legendgroup=c, showlegend=False, hovertemplate=f"{c} indicador ANA"), 1, 1)
    fig.update_yaxes(title_text=rot_un, row=1, col=1, range=_faixa_y(visiveis, x_range))
    if com_clima:
        ref = next((c for c in reversed(codigos) if c in dados.clima), None)  # bacia mais a jusante
        if ref is not None:
            from .dados import passo_frequencia
            cl = dados.clima[ref]

            def dia(col):
                v = cl[col]
                return v.resample("D").sum(min_count=1) if passo_frequencia(dados.freq) < pd.Timedelta(days=1) else v
            if "chuva" in camadas and dados.variavel_chuva in cl:
                p = dia(dados.variavel_chuva)
                fig.add_trace(go.Bar(x=p.index, y=p.values, marker_color=AQUA, marker_line_width=0, opacity=0.8,
                                     name=f"chuva bacia {ref}", hovertemplate="chuva %{y:.1f} mm"), 2, 1)
            if "evapo" in camadas and var_evapo and var_evapo in cl:
                e_ = dia(var_evapo)
                fig.add_trace(go.Scatter(x=e_.index, y=e_.values, mode="lines", line=dict(color=VIOLETA, width=1.4),
                                         name=f"evapo ({var_evapo}) bacia {ref}", hovertemplate="evapo %{y:.2f} mm"), 2, 1)
            fig.update_yaxes(title_text="mm/dia", row=2, col=1)
    if x_range is not None:
        fig.update_xaxes(range=list(x_range))
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.05), row=2 if com_clima else 1, col=1)
    tit = ("Vazoes de todas as estacoes juntas" + (" - vazao especifica (divide pela area)" if especifica else "")
           + " | linha cheia = observado; tracejada = esperado pelas vizinhas; pontos com contorno = anomalia")
    _estilo(fig, tit, 780 if com_clima else 620, topo=100)
    fig.update_layout(bargap=0, hovermode="x unified")
    return fig


# =============================================================================
# Regioes anomalas: mapa de calor estacao x mes
# =============================================================================
def calor(dados, analise, codigos: Optional[List[str]] = None) -> go.Figure:
    if analise is None:
        return vazio()
    codigos = [c for c in (codigos or analise.codigos) if c in analise.resultados]
    linhas = {}
    for c in codigos:
        s = analise.resultados[c].serie
        linhas[dados.nome(c)] = 100 * s["anomalia"].astype(float).where(s["vazao"].notna()).resample("MS").mean()
    df = pd.DataFrame(linhas).T
    if df.empty:
        return vazio("Sem dados.")
    fig = go.Figure(go.Heatmap(
        z=df.values, x=df.columns, y=df.index, colorscale=RAMPA_AZUL, zmin=0,
        zmax=max(5, float(np.nanmax(df.values)) if np.isfinite(df.values).any() else 5),
        xgap=1, ygap=2, colorbar=dict(title=dict(text="% do mes", side="right"), thickness=12),
        hovertemplate="%{y}<br>%{x|%b/%Y}: %{z:.1f}% anomalo<extra></extra>"))
    _estilo(fig, "Onde e quando ha' mais anomalias (% de passos sinalizados por mes) - clique para ampliar",
            max(260, 80 + 45 * len(df)))
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return fig


# =============================================================================
# Mensais
# =============================================================================
def mensal(dados, analise, cod: str) -> go.Figure:
    q = dados.vazao[cod]
    fig = make_subplots(rows=3 if analise else 2, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        subplot_titles=("Chuva mensal acumulada (GEE)", "Vazao media mensal",
                                        "% do mes sinalizado como anomalo")[: 3 if analise else 2])
    ch = dados.variavel_chuva
    if ch and cod in dados.clima:
        pm = dados.clima[cod][ch].resample("MS").sum(min_count=1)
        fig.add_trace(go.Bar(x=pm.index, y=pm.values, marker_color=AQUA, marker_line_width=0, name="chuva (mm/mes)",
                             hovertemplate="%{y:.0f} mm"), 1, 1)
    fig.add_trace(go.Scatter(x=q.resample("MS").mean().index, y=q.resample("MS").mean().values, mode="lines",
                             line=dict(color=TINTA, width=1.6), name="vazao observada"), 2, 1)
    if analise is not None and cod in analise.resultados:
        s = analise.resultados[cod].serie
        limpa = s["vazao"].where(~s["anomalia"])
        fig.add_trace(go.Scatter(x=limpa.resample("MS").mean().index, y=limpa.resample("MS").mean().values,
                                 mode="lines", line=dict(color=AZUL, width=1.6, dash="dot"),
                                 name="vazao sem trechos anomalos"), 2, 1)
        pct = 100 * s["anomalia"].astype(float).where(s["vazao"].notna()).resample("MS").mean()
        fig.add_trace(go.Bar(x=pct.index, y=pct.values, marker_color=LARANJA, marker_line_width=0,
                             name="% anomalo", hovertemplate="%{y:.1f}%"), 3, 1)
        fig.update_yaxes(title_text="%", row=3, col=1)
    fig.update_yaxes(title_text="mm", row=1, col=1)
    fig.update_yaxes(title_text="m3/s", row=2, col=1)
    _estilo(fig, f"Series mensais - {dados.nome(cod)}", 620)
    for ann in fig.layout.annotations:
        ann.update(x=0, xanchor="left", font=dict(size=11, color=TINTA_2))
    fig.update_layout(bargap=0.15)
    return fig


def climatologia(dados, analise, cod: str, outras: Optional[List[str]] = None) -> go.Figure:
    meses = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.07,
                        subplot_titles=("Chuva media por mes (mm)", "Vazao media por mes (m3/s)",
                                        "% anomalo por mes do ano"))
    ch = dados.variavel_chuva
    if ch and cod in dados.clima:
        pm = dados.clima[cod][ch].resample("MS").sum(min_count=1)
        c = pm.groupby(pm.index.month).mean()
        fig.add_trace(go.Bar(x=[meses[i - 1] for i in c.index], y=c.values, marker_color=AQUA, marker_line_width=0,
                             name="chuva", showlegend=False), 1, 1)
    for k, c_ in enumerate([cod] + [o for o in (outras or []) if o != cod]):
        q = dados.vazao[c_]
        m = q.groupby(q.index.month).mean()
        foco = c_ == cod
        fig.add_trace(go.Scatter(x=[meses[i - 1] for i in m.index], y=m.values, mode="lines+markers",
                                 line=dict(color=TINTA if foco else EIXO, width=2 if foco else 1.2),
                                 marker=dict(size=8 if foco else 5), name=dados.nome(c_),
                                 showlegend=not foco and k < 12), 1, 2)
    if analise is not None and cod in analise.resultados:
        s = analise.resultados[cod].serie
        a = 100 * s["anomalia"].astype(float).where(s["vazao"].notna())
        a = a.groupby(a.index.month).mean()
        fig.add_trace(go.Bar(x=[meses[i - 1] for i in a.index], y=a.values, marker_color=LARANJA, marker_line_width=0,
                             name="% anomalo", showlegend=False), 1, 3)
    _estilo(fig, f"Regime medio (climatologia) - {dados.nome(cod)}" +
            (" | linhas cinza = demais estacoes selecionadas" if outras and len(outras) > 1 else ""), 360)
    fig.update_layout(hovermode="closest")
    for ann in fig.layout.annotations:
        ann.update(font=dict(size=11, color=TINTA_2))
    return fig


# =============================================================================
# Montante x jusante
# =============================================================================
def montante_jusante(dados, analise, cod_jusante: str, tolerancia: float) -> go.Figure:
    from .topologia import consistencia_montante_jusante
    r = (analise.consistencia.get(cod_jusante) if analise is not None else None)
    if r is None:
        r = consistencia_montante_jusante(dados, cod_jusante, tolerancia)
    if r is None:
        return vazio("Esta estacao nao tem estacoes a montante cadastradas (coluna codigo_jusante).")
    mont = r.attrs["montantes"]
    lag = r.attrs["defasagem"]
    tol = r.attrs["tolerancia"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.6, 0.4],
                        subplot_titles=(f"Vazao: jusante x soma das montantes ({', '.join(mont)}) defasada {lag} passo(s)",
                                        "Razao Q_jusante / soma Q_montante (log) | linha cinza = 1, tracejada = 1 - tolerancia"))
    S = _scatter(len(r))
    fig.add_trace(S(x=r.index, y=r["q_montante"], mode="lines", line=dict(color=AZUL, width=1.3),
                    name="soma montantes"), 1, 1)
    fig.add_trace(S(x=r.index, y=r["q_jusante"], mode="lines", line=dict(color=TINTA, width=1.1),
                    name=f"jusante {cod_jusante}"), 1, 1)
    v = r[r["p_violacao"] > 0.5]
    fig.add_trace(S(x=v.index, y=v["q_jusante"], mode="markers", name="jusante < montante",
                    marker=dict(size=7, color=LARANJA, line=dict(width=1.5, color=SUPERFICIE))), 1, 1)
    fig.add_trace(S(x=r.index, y=r["razao"], mode="lines", line=dict(color=TINTA_2, width=1), name="razao",
                    showlegend=False, hovertemplate="%{y:.2f}"), 2, 1)
    fig.add_trace(S(x=v.index, y=v["razao"], mode="markers", marker=dict(size=6, color=LARANJA), showlegend=False,
                    hoverinfo="skip"), 2, 1)
    fig.add_hline(y=1, line=dict(color=APAGADO, width=1), row=2, col=1, annotation_text="1 (jusante = montante)",
                  annotation_font_color=APAGADO, annotation_position="top right")
    fig.add_hline(y=1 - tol, line=dict(color=LARANJA, width=1, dash="dash"), row=2, col=1,
                  annotation_text=f"1 - tolerancia ({1 - tol:.2f})", annotation_font_color=LARANJA,
                  annotation_position="bottom left")
    rz = r["razao"].replace([np.inf, -np.inf], np.nan).dropna()
    if len(rz):
        lo_, hi_ = float(min(rz.quantile(0.002), 1 - tol) * 0.9), float(max(rz.quantile(0.998), 1.05) * 1.1)
        fig.update_yaxes(type="log", range=[np.log10(max(lo_, 1e-3)), np.log10(hi_)], row=2, col=1)
    fig.update_yaxes(title_text="m3/s", row=1, col=1)
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.05), row=2, col=1)
    _estilo(fig, f"Consistencia espacial - {dados.nome(cod_jusante)}", 620)
    for ann in fig.layout.annotations[:2]:
        ann.update(x=0, xanchor="left", font=dict(size=11, color=TINTA_2))
    return fig


def dispersao_montante_jusante(dados, analise, cod_jusante: str, tolerancia: float) -> go.Figure:
    from .topologia import consistencia_montante_jusante
    r = analise.consistencia.get(cod_jusante) if analise is not None else None
    if r is None:
        r = consistencia_montante_jusante(dados, cod_jusante, tolerancia)
    if r is None:
        return vazio("")
    r = r.dropna(subset=["q_jusante", "q_montante"])
    r = r[(r["q_jusante"] > 0) & (r["q_montante"] > 0)]
    viol = r["p_violacao"] > 0.5
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=r.loc[~viol, "q_montante"], y=r.loc[~viol, "q_jusante"], mode="markers",
                               marker=dict(size=5, color=AZUL, opacity=0.35), name="consistente"))
    fig.add_trace(go.Scattergl(x=r.loc[viol, "q_montante"], y=r.loc[viol, "q_jusante"], mode="markers",
                               marker=dict(size=7, color=LARANJA), name="jusante < montante"))
    lo, hi = float(r[["q_jusante", "q_montante"]].min().min()), float(r[["q_jusante", "q_montante"]].max().max())
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color=APAGADO, width=1), name="1:1"))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo * (1 - r.attrs.get("tolerancia", tolerancia)),
                                             hi * (1 - r.attrs.get("tolerancia", tolerancia))],
                             mode="lines", line=dict(color=LARANJA, width=1, dash="dash"), name="limite"))
    _estilo(fig, "Soma montante x jusante (log-log)", 420)
    fig.update_xaxes(type="log", title_text="soma Q montante (m3/s)", showgrid=True, gridcolor=GRADE)
    fig.update_yaxes(type="log", title_text="Q jusante (m3/s)")
    fig.update_layout(hovermode="closest")
    return fig


# =============================================================================
# Desempenho do modelo
# =============================================================================
def curvas_perda(analise) -> go.Figure:
    if analise is None:
        return vazio()
    info = analise.estado.info
    itens = {"modelo global": info["global"]} if "global" in info else \
        {c: info[c] for c in analise.codigos if isinstance(info.get(c), dict) and "historico" in info[c]}
    if not itens:
        return vazio("Este metodo nao tem treino iterativo.", 300)
    fig = go.Figure()
    cores = [AZUL, LARANJA, AQUA, VIOLETA]
    for k, (nome, it) in enumerate(itens.items()):
        cor = cores[k] if k < 4 else EIXO
        h = it["historico"]
        fig.add_trace(go.Scatter(y=h["validacao"], mode="lines", line=dict(color=cor, width=2), name=f"{nome} (validacao)"))
        fig.add_trace(go.Scatter(y=h["treino"], mode="lines", line=dict(color=cor, width=1, dash="dot"),
                                 name=f"{nome} (treino)", showlegend=k < 4))
    _estilo(fig, "Curvas de perda (MSE na escala normalizada)", 360)
    fig.update_yaxes(type="log")
    fig.update_xaxes(title_text="epoca")
    return fig


def obs_prev(analise, cod: str) -> go.Figure:
    if analise is None or cod not in analise.resultados:
        return vazio()
    s = analise.resultados[cod].serie
    s = s[(s["conjunto"] == "teste") & s["vazao"].notna() & s["previsto"].notna()]
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=s.loc[~s["anomalia"], "vazao"], y=s.loc[~s["anomalia"], "previsto"], mode="markers",
                               marker=dict(size=5, color=AZUL, opacity=0.4), name="normal"))
    fig.add_trace(go.Scattergl(x=s.loc[s["anomalia"], "vazao"], y=s.loc[s["anomalia"], "previsto"], mode="markers",
                               marker=dict(size=7, color=LARANJA), name="sinalizado"))
    m = float(max(s["vazao"].max(), s["previsto"].max())) if len(s) else 1
    fig.add_trace(go.Scatter(x=[0.01, m], y=[0.01, m], mode="lines", line=dict(color=APAGADO, width=1), name="1:1"))
    _estilo(fig, f"Observado x previsto no teste - {cod}", 360)
    fig.update_xaxes(type="log", title_text="observado (m3/s)", showgrid=True, gridcolor=GRADE)
    fig.update_yaxes(type="log", title_text="previsto (m3/s)")
    fig.update_layout(hovermode="closest")
    return fig
