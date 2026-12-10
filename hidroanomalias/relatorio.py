"""
Relatorio de eventos anomalos em planilha Excel:

  aba "Eventos"     1 linha por evento: estacao, inicio, fim, duracao, probabilidade,
                    tipo, JUSTIFICATIVA (texto), numeros de apoio e link para o grafico
  aba "Graficos"    zoom de cada evento com as vazoes de TODAS as estacoes, a estacao do
                    evento em destaque, o esperado pelas vizinhas e a chuva
  aba "Parametros"  como a analise foi feita

    from hidroanomalias.relatorio import exportar_eventos_excel
    exportar_eventos_excel(analise, dados, "eventos_anomalos.xlsx")

Os graficos sao feitos com matplotlib (nao depende de navegador).
"""
from __future__ import annotations

import io
from typing import List, Optional

import numpy as np
import pandas as pd

CORES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6", "#e87ba4", "#008300", "#e34948"]


# ---------------------------------------------------------------------------
# justificativa
# ---------------------------------------------------------------------------
def _pct(a, b):
    return 100 * (a / b - 1) if b and np.isfinite(a) and np.isfinite(b) and b > 0 else np.nan


def _fmt(v, casas=1):
    if v is None or not np.isfinite(v):
        return "-"
    return f"{v:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def justificar(analise, dados, cod: str, ev: pd.Series) -> dict:
    """Monta a justificativa em texto a partir das evidencias do evento."""
    from .dados import passos_por_dia
    s = analise.resultados[cod].serie
    t = s.loc[ev["inicio"]:ev["fim"]]
    q = t["vazao"].mean()
    prev = t["previsto"].mean()
    ref = t["q_ref"].mean() if "q_ref" in t else np.nan
    pm = t["p_metodo"].max()
    pr = t["p_regional"].max() if "p_regional" in t else np.nan
    pe = t["p_espacial"].max() if "p_espacial" in t else np.nan
    preg = t["p_regras"].max() if "p_regras" in t else np.nan
    ppd = passos_por_dia(dados.freq)
    motivos = [f"vazao media no evento {_fmt(q)} m3/s"]

    # 1) regras fisicas
    if np.isfinite(preg) and preg >= 1:
        vals = t["vazao"].dropna()
        if (vals < 0).any():
            motivos.append("vazao negativa registrada")
        elif len(vals) and vals.nunique() <= 2:
            motivos.append(f"valor repetido ({_fmt(vals.iloc[0])} m3/s) por {_fmt(len(vals) / ppd, 1)} dia(s): "
                           "indicio de sensor travado")
        else:
            motivos.append("regra fisica violada (valor repetido/negativo)")
    if (t["vazao"].fillna(1) == 0).mean() > 0.5:
        motivos.append("vazao zero registrada")

    # 2) LSTM
    d_prev = _pct(q, prev)
    if np.isfinite(pm) and pm >= 0.9:
        sentido = "acima" if d_prev > 0 else "abaixo"
        motivos.append(f"{_fmt(abs(d_prev), 0)}% {sentido} da prevista pelo LSTM ({_fmt(prev)} m3/s; p={pm:.3f})")

    # 3) vizinhas
    d_ref = _pct(q, ref)
    if np.isfinite(pr) and pr >= 0.9:
        sentido = "acima" if d_ref > 0 else "abaixo"
        motivos.append(f"{_fmt(abs(d_ref), 0)}% {sentido} do esperado pelas estacoes vizinhas "
                       f"({_fmt(ref)} m3/s; p={pr:.3f})")
    elif np.isfinite(ref):
        motivos.append(f"coerente com as vizinhas (esperado {_fmt(ref)} m3/s, diferenca {_fmt(d_ref, 0)}%)")

    # 4) montante x jusante
    if np.isfinite(pe) and pe >= 0.5:
        frases = []
        jus = dados.jusante(cod)
        if cod in analise.consistencia:  # a estacao e' jusante de alguem
            r = analise.consistencia[cod].loc[ev["inicio"]:ev["fim"]]
            if len(r) and r["razao"].notna().any():
                frases.append(f"vazao menor que a soma das montantes ({', '.join(r.attrs.get('montantes', []))}): "
                              f"razao jusante/montante = {_fmt(r['razao'].min(), 2)}")
        if jus and jus in analise.consistencia:
            r = analise.consistencia[jus]
            lag = r.attrs.get("defasagem", 0)
            r = r.shift(-lag).loc[ev["inicio"]:ev["fim"]]
            if len(r) and r["razao"].notna().any() and r["razao"].min() < 1:
                frases.append(f"a estacao de jusante {jus} registrou MENOS vazao que esta "
                              f"(razao = {_fmt(r['razao'].min(), 2)})")
        motivos.append("inconsistencia montante-jusante: " + ("; ".join(frases) if frases else f"p={pe:.3f}"))

    # 5) indicador da fonte
    if "indicador" in s and s.loc[ev["inicio"]:ev["fim"], "indicador"].any():
        motivos.append("a propria ANA marcou codigo de qualidade suspeito no periodo")

    # contexto: chuva e simultaneidade
    chuva = np.nan
    ch = dados.variavel_chuva
    if ch and cod in dados.clima:
        ini = ev["inicio"] - pd.Timedelta(days=3)
        chuva = float(dados.clima[cod][ch].loc[ini:ev["fim"]].sum())
    outras = int(ev.get("outras_estacoes_simultaneas", 0) or 0)

    # conclusao (a mais especifica primeiro)
    descolada = np.isfinite(pr) and pr >= 0.99
    coerente = np.isfinite(d_ref) and abs(d_ref) < 10
    if np.isfinite(preg) and preg >= 1:
        conclusao = "Provavel falha de sensor/transmissao"
    elif descolada and np.isfinite(pe) and pe >= 0.5:
        conclusao = "Provavel problema NESTA estacao: descolada das vizinhas e inconsistente com montante/jusante (ex.: curva-chave)"
    elif descolada and outras == 0:
        conclusao = "Provavel problema NESTA estacao (descolada das vizinhas)"
    elif np.isfinite(pe) and pe >= 0.5:
        conclusao = "Inconsistencia montante-jusante: verificar curva-chave desta estacao e da vizinha"
    elif outras >= 2 and not descolada:
        conclusao = "Provavel evento hidrologico real (varias estacoes juntas): verificar antes de descartar"
    elif coerente:
        conclusao = "Coerente com as vizinhas, mas fora do previsto pelo modelo: possivel evento real, verificar"
    elif np.isfinite(d_prev) and d_prev > 0 and np.isfinite(chuva) and chuva > 30:
        conclusao = "Possivel cheia real subestimada pelo modelo: verificar"
    else:
        conclusao = "Suspeito: verificar"
    contexto = []
    if np.isfinite(chuva):
        contexto.append(f"chuva de {_fmt(chuva, 0)} mm na bacia (3 dias antes ate' o fim)")
    contexto.append("nenhuma outra estacao anomala no mesmo periodo" if outras == 0
                    else f"{outras} outra(s) estacao(oes) anomala(s) no mesmo periodo")
    texto = f"{conclusao}. Evidencias: " + "; ".join(motivos) + ". Contexto: " + "; ".join(contexto) + "."
    return {"conclusao": conclusao, "justificativa": texto, "vazao_media": q, "previsto_lstm": prev,
            "esperado_vizinhas": ref, "desvio_lstm_pct": d_prev, "desvio_vizinhas_pct": d_ref,
            "chuva_mm": chuva, "p_lstm": pm, "p_vizinhas": pr, "p_montante_jusante": pe, "p_regras": preg}


# ---------------------------------------------------------------------------
# grafico do evento (matplotlib)
# ---------------------------------------------------------------------------
def grafico_evento(analise, dados, cod: str, ev: pd.Series, largura=10, altura=5.2, dpi=100) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from .dados import passos_por_dia

    ppd = passos_por_dia(dados.freq)
    dur = ev["fim"] - ev["inicio"]
    pad = max(dur * 3, pd.Timedelta(days=10 if ppd <= 1 else 3))
    a, b = ev["inicio"] - pad, ev["fim"] + pad
    fig, (ax, axc) = plt.subplots(2, 1, figsize=(largura, altura), sharex=True,
                                  gridspec_kw={"height_ratios": [3.2, 1], "hspace": 0.08}, dpi=dpi)
    for k, c in enumerate(dados.codigos):
        cor = CORES[k % len(CORES)]
        q = dados.vazao[c].loc[a:b]
        foco = c == cod
        ax.plot(q.index, q.values, color=cor, lw=2.4 if foco else 1.3, alpha=1 if foco else 0.85,
                label=dados.nome(c) + ("  <- evento" if foco else ""), zorder=3 if foco else 2)
        res = analise.resultados.get(c)
        if res is not None:
            s = res.serie.loc[a:b]
            if foco and "q_ref" in s and s["q_ref"].notna().any():
                ax.plot(s.index, s["q_ref"], color=cor, lw=1.4, ls="--", label="esperado pelas vizinhas", zorder=2)
            if foco:
                ax.plot(s.index, s["previsto"], color="#52514e", lw=1.0, ls=":", label="previsto LSTM", zorder=2)
            an = s[s["anomalia"] & s["vazao"].notna()]
            ax.scatter(an.index, an["vazao"], s=34 if foco else 18, color=cor, edgecolor="#0b0b0b",
                       linewidth=1.0, zorder=4)
    ax.axvspan(ev["inicio"] - pd.Timedelta(hours=12 if ppd <= 1 else 0.5),
               ev["fim"] + pd.Timedelta(hours=12 if ppd <= 1 else 0.5), color="#eb6834", alpha=0.13, lw=0)
    ax.set_ylabel("vazao (m3/s)")
    ax.grid(axis="y", color="#e1e0d9", lw=0.8)
    ax.legend(fontsize=7.5, loc="upper left", frameon=False, ncol=2)
    ax.set_title(f"{dados.nome(cod)} | {ev['inicio']:%d/%m/%Y} a {ev['fim']:%d/%m/%Y} | p max = {ev['p_max']:.3f}",
                 fontsize=10, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
        axc.spines[sp].set_visible(False)
    ch = dados.variavel_chuva
    if ch and cod in dados.clima:
        p = dados.clima[cod][ch].loc[a:b]
        if ppd > 1:
            p = p.resample("D").sum(min_count=1)
        axc.bar(p.index, p.values, width=0.8 if ppd <= 1 else 0.8, color="#1baf7a")
        axc.axvspan(ev["inicio"], ev["fim"], color="#eb6834", alpha=0.13, lw=0)
    axc.set_ylabel("chuva\n(mm/dia)", fontsize=8)
    axc.grid(axis="y", color="#e1e0d9", lw=0.8)
    axc.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m/%y"))
    fig.autofmt_xdate()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# planilha
# ---------------------------------------------------------------------------
def tabela_eventos_justificada(analise, dados, codigos: Optional[List[str]] = None) -> pd.DataFrame:
    ev = analise.tabela_eventos()
    if codigos:
        ev = ev[ev["estacao"].isin(codigos)]
    linhas = []
    for _, e in ev.iterrows():
        j = justificar(analise, dados, e["estacao"], e)
        linhas.append({**e.to_dict(), **j})
    df = pd.DataFrame(linhas)
    if len(df):
        df = df.sort_values(["inicio", "estacao"]).reset_index(drop=True)
    return df


def exportar_eventos_excel(analise, dados, destino=None, codigos: Optional[List[str]] = None,
                           com_graficos: bool = True, max_graficos: int = 300, progresso=None) -> bytes:
    """Gera a planilha. destino = caminho .xlsx (opcional). Devolve os bytes do arquivo."""
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.utils import get_column_letter

    from .dados import passo_frequencia

    df = tabela_eventos_justificada(analise, dados, codigos)
    wb = Workbook()
    ws = wb.active
    ws.title = "Eventos"
    fonte = Font(name="Arial", size=10)
    negrito = Font(name="Arial", size=10, bold=True, color="FFFFFF")
    cab = PatternFill("solid", fgColor="1C5CAB")
    fino = Side(style="thin", color="C3C2B7")
    borda = Border(left=fino, right=fino, top=fino, bottom=fino)
    passo = passo_frequencia(dados.freq)
    diario = passo >= pd.Timedelta(days=1)
    fmt_data = "dd/mm/yyyy" if diario else "dd/mm/yyyy hh:mm"

    colunas = [  # (titulo, chave, largura, formato)
        ("N", None, 5, "0"), ("Estacao", "estacao", 11, "@"), ("Nome", "nome", 22, "@"),
        ("Inicio", "inicio", 13 if diario else 17, fmt_data), ("Fim", "fim", 13 if diario else 17, fmt_data),
        ("Duracao (dias)", "dias", 9, "0.0"), ("Conclusao", "conclusao", 34, "@"),
        ("Justificativa", "justificativa", 90, "@"), ("Tipo (automatico)", "tipo", 20, "@"),
        ("p max", "p_max", 8, "0.000"), ("Vazao media (m3/s)", "vazao_media", 11, "#,##0.0"),
        ("Previsto LSTM (m3/s)", "previsto_lstm", 11, "#,##0.0"),
        ("Esperado vizinhas (m3/s)", "esperado_vizinhas", 11, "#,##0.0"),
        ("Desvio LSTM", "desvio_lstm_pct", 9, "0%"), ("Desvio vizinhas", "desvio_vizinhas_pct", 9, "0%"),
        ("Chuva (mm)", "chuva_mm", 9, "#,##0"), ("Outras estacoes simultaneas", "outras_estacoes_simultaneas", 10, "0"),
        ("Periodo", "conjunto", 10, "@"), ("Grafico", None, 11, "@"),
        ("Validacao do analista", None, 14, "@"), ("Observacoes do analista", None, 45, "@"),
    ]
    col_graf = 1 + [t for t, *_ in colunas].index("Grafico")
    col_valid = 1 + [t for t, *_ in colunas].index("Validacao do analista")
    col_obs = 1 + [t for t, *_ in colunas].index("Observacoes do analista")
    for j, (tit, _, larg, _) in enumerate(colunas, 1):
        c = ws.cell(row=1, column=j, value=tit)
        c.font, c.fill, c.border = negrito, cab, borda
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        ws.column_dimensions[get_column_letter(j)].width = larg
    ws.row_dimensions[1].height = 42
    ws.freeze_panes = "B2"

    wg = wb.create_sheet("Graficos")
    wg.column_dimensions["A"].width = 140
    linha_g = 1
    entrada = PatternFill("solid", fgColor="FFF7D6")
    for i, (_, e) in enumerate(df.iterrows(), start=1):
        r = i + 1
        e = e.copy()
        e["nome"] = dados.estacoes.loc[e["estacao"], "nome"] if e["estacao"] in dados.estacoes.index else ""
        e["dias"] = e["passos"] * passo / pd.Timedelta(days=1)
        for k in ("desvio_lstm_pct", "desvio_vizinhas_pct"):
            e[k] = e[k] / 100 if np.isfinite(e[k]) else None
        for j, (tit, chave, _, fmt) in enumerate(colunas, 1):
            if tit == "N":
                v = i
            elif chave is None:
                v = None
            else:
                v = e.get(chave)
                if isinstance(v, (float, np.floating)) and not np.isfinite(v):
                    v = None
                elif isinstance(v, pd.Timestamp):
                    v = v.to_pydatetime()
                elif isinstance(v, np.generic):
                    v = v.item()
            c = ws.cell(row=r, column=j, value=v)
            c.font, c.border, c.number_format = fonte, borda, fmt
            c.alignment = Alignment(wrap_text=tit in ("Justificativa", "Conclusao", "Nome", "Observacoes do analista"),
                                    vertical="top", horizontal="center" if j == col_valid else None)
        ws.cell(row=r, column=col_valid).fill = entrada
        ws.cell(row=r, column=col_obs).fill = entrada
        if com_graficos and i <= max_graficos:
            wg.cell(row=linha_g, column=1, value=f"Evento {i} - {e['nome']} ({e['estacao']}) - {e['conclusao']}").font = \
                Font(name="Arial", size=11, bold=True)
            wg.cell(row=linha_g + 1, column=1, value=e["justificativa"]).font = Font(name="Arial", size=9)
            wg.cell(row=linha_g + 1, column=1).alignment = Alignment(wrap_text=True, vertical="top")
            wg.row_dimensions[linha_g + 1].height = 48
            png = grafico_evento(analise, dados, e["estacao"], e)
            img = XLImage(io.BytesIO(png))
            img.width, img.height = 900, int(900 * img.height / img.width)
            wg.add_image(img, f"A{linha_g + 2}")
            link = ws.cell(row=r, column=col_graf, value="ver grafico")
            link.hyperlink = f"#Graficos!A{linha_g}"
            link.font = Font(name="Arial", size=10, color="1C5CAB", underline="single")
            linha_g += 2 + int(np.ceil(img.height / 20)) + 2
        ws.row_dimensions[r].height = 75
        if progresso:
            progresso(i / max(len(df), 1), f"evento {i}/{len(df)}")
    if len(df):
        # lista suspensa SIM/NAO na coluna de validacao
        letra = get_column_letter(col_valid)
        dv = DataValidation(type="list", formula1='"SIM,NÃO"', allow_blank=True, showDropDown=False)
        dv.error, dv.errorTitle = "Escolha SIM ou NÃO na lista.", "Valor invalido"
        dv.prompt, dv.promptTitle = "SIM = anomalia confirmada; NÃO = descartada", "Validacao do analista"
        dv.showErrorMessage = dv.showInputMessage = True
        ws.add_data_validation(dv)
        dv.add(f"{letra}2:{letra}{len(df) + 1}")
        ws.auto_filter.ref = f"A1:{get_column_letter(len(colunas))}{len(df) + 1}"
    else:
        ws.cell(row=2, column=1, value="Nenhum evento anomalo com os parametros atuais.").font = fonte

    wp = wb.create_sheet("Parametros")
    linhas = [("Analise", analise.rotulo), ("Metodo", analise.metodo_id), ("Modo", analise.modo),
              ("Frequencia", dados.freq), ("Estacoes", ", ".join(analise.codigos)),
              ("Chuva usada", dados.variavel_chuva or "-"), ("", "")]
    linhas += [(f"deteccao: {k}", str(v)) for k, v in analise.parametros_deteccao.items()]
    linhas += [("", "")] + [(f"modelo: {k}", str(v)) for k, v in analise.parametros.items()]
    linhas += [("", ""), ("Como ler", "p = probabilidade de anomalia (1 - valor-p). Esperado pelas vizinhas = regressao "
                                      "robusta das vazoes das outras estacoes. 'Validacao do analista' (aba Eventos, "
                                      "amarelo): escolha SIM (anomalia confirmada) ou NÃO (descartada) na lista. "
                                      "'Observacoes do analista': texto livre com o motivo da decisao.")]
    wp.column_dimensions["A"].width = 32
    wp.column_dimensions["B"].width = 110
    for i, (k, v) in enumerate(linhas, 1):
        wp.cell(row=i, column=1, value=k).font = Font(name="Arial", size=10, bold=True)
        c = wp.cell(row=i, column=2, value=v)
        c.font, c.alignment = fonte, Alignment(wrap_text=True)
    buf = io.BytesIO()
    wb.save(buf)
    dados_xlsx = buf.getvalue()
    if destino:
        with open(destino, "wb") as f:
            f.write(dados_xlsx)
    return dados_xlsx
