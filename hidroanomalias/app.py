"""
Plataforma interativa de deteccao de anomalias em vazao (Dash).

Uso local:    python app.py                      (abre em http://127.0.0.1:8050)
No Colab:     from hidroanomalias.app import criar_app
              app = criar_app("config.yaml", raiz="/content/drive/MyDrive/...")
              app.run(jupyter_mode="inline")      # ou "external" para abrir em outra aba

O treino e a calibracao rodam numa thread; a barra lateral mostra o progresso.
Cada analise treinada e' salva em pasta_resultados/*.pt e pode ser recarregada.
"""
from __future__ import annotations

import glob
import io
import os
import threading
import traceback
from datetime import datetime

import numpy as np
import pandas as pd
from dash import ALL, Dash, Input, Output, State, ctx, dash_table, dcc, html, no_update

from . import graficos as G
from .dados import carregar_config, carregar_dados
from .metodos import REGISTRO
from .metricas import classificar_nse, metricas_previsao, tabela_metricas
from .pipeline import PARAMETROS_DETECCAO, Analise, executar, padroes_deteccao, repontuar

CSS = """
body { margin:0; background:#f4f4f1; font-family: Inter, system-ui, -apple-system, 'Segoe UI', sans-serif; color:#0b0b0b; }
.raiz { display:flex; min-height:100vh; }
.lateral { width:330px; min-width:330px; background:#fcfcfb; border-right:1px solid #e1e0d9; padding:14px 16px;
           overflow-y:auto; max-height:100vh; box-sizing:border-box; position:sticky; top:0; }
.principal { flex:1; padding:12px 18px; min-width:0; }
h1 { font-size:19px; margin:4px 0 2px 0; color:#0d366b; }
.sub { font-size:12px; color:#52514e; margin-bottom:10px; }
h4 { font-size:13px; margin:14px 0 6px 0; color:#0d366b; text-transform:uppercase; letter-spacing:.04em; }
.par { margin-bottom:6px; }
.par label { font-size:12px; color:#52514e; display:block; margin-bottom:2px; }
.par input[type=number] { width:100%; box-sizing:border-box; padding:4px 6px; border:1px solid #c3c2b7; border-radius:4px; }
.btn { width:100%; padding:8px; border:none; border-radius:6px; font-weight:600; cursor:pointer; margin-top:6px; }
.btn-1 { background:#1c5cab; color:white; } .btn-2 { background:#e1e0d9; color:#0b0b0b; }
.btn:disabled { opacity:.5; cursor:wait; }
.aviso { font-size:11px; color:#a34a1a; font-style:italic; margin-top:4px; }
.caixa { background:#eef4fc; border-radius:6px; padding:8px 10px; font-size:12px; margin-top:8px; }
.progresso { font-size:12px; color:#1c5cab; min-height:18px; margin-top:6px; white-space:pre-wrap; }
.barra-topo { display:flex; gap:12px; align-items:center; margin-bottom:6px; flex-wrap:wrap; }
.cartao { background:#fcfcfb; border:1px solid #e1e0d9; border-radius:8px; padding:8px; margin-bottom:10px; }
details summary { cursor:pointer; font-size:12px; color:#1c5cab; margin:4px 0; }
.ajuda { font-size:10.5px; color:#898781; }
pre { white-space:pre-wrap; font-size:12px; }
"""


def _campo(p, tipo_id, valor=None):
    v = p.padrao if valor is None else valor
    idd = {"type": tipo_id, "id": p.id}
    if p.tipo == "escolha":
        ctrl = dcc.Dropdown(id=idd, options=[{"label": str(o), "value": o} for o in p.opcoes], value=v,
                            clearable=False, style={"fontSize": "12px"})
    elif p.tipo == "bool":
        ctrl = dcc.Checklist(id=idd, options=[{"label": " sim", "value": "sim"}], value=["sim"] if v else [],
                             style={"fontSize": "12px"})
    else:
        ctrl = dcc.Input(id=idd, type="number", value=v, min=p.minimo, max=p.maximo,
                         step=p.passo if p.passo else "any", debounce=True)
    return html.Div([html.Label(p.rotulo, title=p.ajuda), ctrl,
                     html.Div(p.ajuda, className="ajuda") if p.ajuda else None], className="par")


def _ler_valores(ids, valores, lista_param):
    tipos = {p.id: p.tipo for p in lista_param}
    out = {}
    for i, v in zip(ids, valores):
        pid = i["id"]
        if tipos.get(pid) == "bool":
            out[pid] = bool(v)
        elif v is not None:
            out[pid] = v
    return out


def criar_app(config: str = "config.yaml", dados=None, **sobrescrever_config) -> Dash:
    cfg = carregar_config(config, **sobrescrever_config) if dados is None else dados.cfg
    dados = dados or carregar_dados(cfg)
    pasta_res = cfg["pasta_resultados"]
    os.makedirs(pasta_res, exist_ok=True)

    E = {"analise": None, "versao": 0, "rodando": False, "msg": "", "frac": 0.0, "erro": None,
         "cal": None, "cal_versao": 0}
    trava = threading.Lock()

    def progresso(frac, msg):
        E["frac"], E["msg"] = frac, msg

    def em_thread(fn):
        def alvo():
            try:
                fn()
                E["erro"] = None
            except Exception as ex:  # mostra o erro na barra lateral
                E["erro"] = f"{type(ex).__name__}: {ex}"
                traceback.print_exc()
            finally:
                E["rodando"] = False
        E["rodando"] = True
        E["erro"] = None
        threading.Thread(target=alvo, daemon=True).start()

    def salvas():
        arqs = sorted(glob.glob(os.path.join(pasta_res, "*.pt")), key=os.path.getmtime, reverse=True)
        return [{"label": os.path.basename(a), "value": a} for a in arqs]

    from .dados import passo_frequencia
    passo_dados = passo_frequencia(cfg["frequencia"])
    escala = "horaria" if passo_dados < pd.Timedelta(days=1) else "diaria" if passo_dados == pd.Timedelta(days=1) \
        else str(passo_dados)

    def compativel(a):
        pa = a.passo()
        return pa is None or abs(pa - passo_dados) < passo_dados / 2

    # carrega a analise mais recente DA MESMA ESCALA, se houver
    for item in salvas():
        try:
            a = Analise.carregar(item["value"])
        except Exception as ex:
            print("[aviso] nao consegui carregar", item["label"], ex)
            continue
        if compativel(a):
            E["analise"] = a
            E["msg"] = f"analise carregada: {item['label']}"
            break
        print(f"[aviso] {item['label']} e' de outra escala de tempo - ignorada")

    det_inicial = {**padroes_deteccao(), **(cfg.get("parametros_deteccao") or {}),
                   **(E["analise"].parametros_deteccao if E["analise"] is not None else {})}
    codigos = dados.codigos
    opc_est = [{"label": " " + dados.nome(c), "value": c} for c in codigos]
    jusantes = [c for c in codigos if dados.montantes(c)]
    metodo0 = "lstm" if "lstm" in REGISTRO else next(iter(REGISTRO))

    app = Dash(__name__, title="Deteccao de anomalias - vazao", suppress_callback_exceptions=True)
    app.index_string = app.index_string.replace("</head>", f"<style>{CSS}</style></head>")

    lateral = html.Div(className="lateral", children=[
        html.H1("Deteccao de anomalias em vazao"),
        html.Div("LSTM (Park et al., 2022) + consistencia montante-jusante + regras fisicas", className="sub"),
        html.Div(f"Escala: {escala.upper()} ({cfg['frequencia']})", className="caixa",
                 style={"fontWeight": 700, "margin": "0 0 8px 0"}),
        html.H4("1. Estacoes"),
        dcc.Checklist(id="estacoes", options=opc_est, value=codigos, style={"fontSize": "12px"},
                      inputStyle={"marginRight": "4px"}),
        html.Div([html.A("todas", id="lk-todas", href="#"), " | ", html.A("so' a primeira", id="lk-uma", href="#")],
                 style={"fontSize": "12px"}),
        html.H4("2. Metodo"),
        dcc.Dropdown(id="metodo", options=[{"label": m.nome, "value": k} for k, m in REGISTRO.items()],
                     value=metodo0, clearable=False),
        html.Div(id="aviso-metodo", className="aviso"),
        dcc.RadioItems(id="modo", options=[{"label": " individual (1 modelo por estacao)", "value": "individual"},
                                           {"label": " grupo (1 modelo global)", "value": "grupo"}],
                       value="individual", style={"fontSize": "12px", "marginTop": "6px"}),
        html.H4("3. Parametros"),
        html.Details([html.Summary("do modelo (exigem retreino)"), html.Div(id="painel-modelo")]),
        html.Details([html.Summary("de deteccao (aplicam sem retreinar)"), html.Div(id="painel-det-metodo"),
                      html.Div([_campo(p, "det", det_inicial.get(p.id)) for p in PARAMETROS_DETECCAO])], open=True),
        html.Button("Treinar e detectar", id="btn-treinar", className="btn btn-1"),
        html.Button("Reaplicar deteccao (sem retreinar)", id="btn-reaplicar", className="btn btn-2"),
        html.Div(id="progresso", className="progresso"),
        html.H4("4. Calibracao automatica"),
        html.Div(["Injeta anomalias sinteticas no periodo de teste da estacao FOCO e busca os parametros de "
                  "deteccao que melhor as recuperam (nao retreina a rede)."], className="ajuda"),
        html.Div([html.Label("Otimizar"), dcc.Dropdown(id="cal-obj", options=["F1", "Precisao", "Revocacao"],
                                                         value="F1", clearable=False)], className="par"),
        html.Div([html.Label("Tentativas"), dcc.Input(id="cal-n", type="number", value=30, min=5, max=300, step=5)],
                 className="par"),
        html.Button("Calibrar deteccao", id="btn-calibrar", className="btn btn-2"),
        html.Div(id="cal-res", className="caixa", style={"display": "none"}),
        html.H4("5. Analises salvas"),
        dcc.Dropdown(id="salvas", options=salvas(), placeholder="escolha um arquivo .pt"),
        html.Button("Carregar", id="btn-carregar", className="btn btn-2"),
        html.H4("6. Exportar"),
        html.Button("Series (.csv)", id="btn-csv", className="btn btn-2"),
        html.Button("Regioes anomalas (.csv)", id="btn-ev", className="btn btn-2"),
        dcc.Loading(html.Button("Relatorio de eventos com graficos e justificativa (.xlsx)", id="btn-xlsx",
                                className="btn btn-1"), type="dot"),
        html.Div("Planilha com 1 linha por evento (data, estacao, justificativa) e o zoom das estacoes em cada "
                 "evento. Usa as estacoes marcadas e os parametros atuais.", className="ajuda"),
        dcc.Download(id="dl-csv"), dcc.Download(id="dl-ev"), dcc.Download(id="dl-xlsx"),
        dcc.Interval(id="relogio", interval=1200),
        dcc.Store(id="versao", data=0), dcc.Store(id="cal-versao", data=0), dcc.Store(id="zoom", data=None),
    ])

    principal = html.Div(className="principal", children=[
        html.Div(className="barra-topo", children=[
            html.Span("Estacao foco:", style={"fontSize": "13px", "fontWeight": 600}),
            dcc.Dropdown(id="foco", options=[{"label": dados.nome(c), "value": c} for c in codigos],
                         value=codigos[0], clearable=False, style={"width": "340px"}),
            dcc.Checklist(id="ver-gabarito", options=[{"label": " mostrar gabarito (se houver)", "value": "s"}],
                          value=["s"], style={"fontSize": "12px"}),
        ]),
        dcc.Tabs(id="abas", value="mapa", children=[
            dcc.Tab(label="Mapa", value="mapa", children=[
                html.Div(className="cartao", children=[
                    html.Div(className="barra-topo", children=[
                        dcc.RadioItems(id="mapa-metrica", value="pct", inline=True, style={"fontSize": "12px"},
                                       options=[{"label": " % do tempo anomalo  ", "value": "pct"},
                                                {"label": " p99 da probabilidade", "value": "p99"}]),
                        html.Span("Fundo:", style={"fontSize": "12px", "marginLeft": "12px"}),
                        dcc.Dropdown(id="mapa-fundo", value="satelite", clearable=False, style={"width": "260px"},
                                     options=[{"label": v, "value": k} for k, v in G.FUNDOS.items()]),
                        dcc.RadioItems(id="mapa-enquadre", value="bacias", inline=True, style={"fontSize": "12px"},
                                       options=[{"label": " bacias  ", "value": "bacias"},
                                                {"label": " Brasil", "value": "brasil"}]),
                    ]),
                    html.Div(style={"display": "flex", "gap": "10px", "alignItems": "flex-start"}, children=[
                        html.Div(style={"flex": "1 1 62%", "minWidth": 0}, children=[
                            dcc.Graph(id="fig-mapa", config={"scrollZoom": True}),
                            html.Div("Clique numa bacia ou estacao para ver a ficha climatica e torna-la a estacao "
                                     "foco. Role o mouse para aproximar.", className="ajuda")]),
                        html.Div(id="ficha", style={"flex": "1 1 38%", "minWidth": "320px", "fontSize": "12px"}),
                    ])]),
                html.Div(id="tab-resumo", className="cartao")]),
            dcc.Tab(label="Serie temporal", value="serie", children=[
                html.Div(className="cartao", children=[dcc.Graph(id="fig-serie")])]),
            dcc.Tab(label="Todas as estacoes", value="todas", children=[
                html.Div(className="cartao", children=[
                    html.Div(className="barra-topo", children=[
                        html.Span("Mostrar:", style={"fontSize": "13px", "fontWeight": 600}),
                        dcc.Checklist(id="todas-camadas", inline=True, style={"fontSize": "13px"},
                                      inputStyle={"marginRight": "4px", "marginLeft": "10px"},
                                      options=[{"label": v, "value": k} for k, v in G.CAMADAS.items()],
                                      value=["anomalias", "chuva"]),
                        html.Span("Evapo:", style={"fontSize": "13px", "marginLeft": "12px"}),
                        dcc.Dropdown(id="todas-evapo", options=G.variaveis_evapo(dados),
                                     value=(G.variaveis_evapo(dados) or [None])[0], clearable=False,
                                     style={"width": "240px"}),
                    ]),
                    html.Div(className="barra-topo", children=[
                        html.Span("Graficos:", style={"fontSize": "13px", "fontWeight": 600}),
                        dcc.RadioItems(id="todas-layout", value="juntas", inline=True, style={"fontSize": "13px"},
                                       inputStyle={"marginRight": "4px", "marginLeft": "10px"},
                                       options=[{"label": "vazoes juntas (mesmo grafico)", "value": "juntas"},
                                                {"label": "uma embaixo da outra", "value": "empilhadas"}]),
                        html.Span("Unidade:", style={"fontSize": "13px", "fontWeight": 600, "marginLeft": "14px"}),
                        dcc.RadioItems(id="todas-unidade", value="m3s", inline=True, style={"fontSize": "13px"},
                                       inputStyle={"marginRight": "4px", "marginLeft": "10px"},
                                       options=[{"label": "m3/s", "value": "m3s"},
                                                {"label": "L/s/km2 (divide pela area)", "value": "especifica"}]),
                    ]),
                    html.Div("Estacoes = as marcadas na barra lateral. Arraste no grafico ou use a barra de baixo "
                             "para aproximar. Se so' uma estacao se descola das outras, e' suspeito; se todas "
                             "sobem juntas, e' evento real.", className="ajuda"),
                    dcc.Graph(id="fig-todas", config={"scrollZoom": False})])]),
            dcc.Tab(label="Regioes anomalas", value="regioes", children=[
                html.Div(className="cartao", children=[dcc.Graph(id="fig-calor")]),
                html.Div(className="cartao", children=[
                    html.Div("Regioes com maior probabilidade de anomalia (clique numa linha para ver na serie)",
                             style={"fontWeight": 600, "fontSize": "13px", "marginBottom": "6px"}),
                    html.Div(id="tab-eventos")])]),
            dcc.Tab(label="Chuva e vazao mensais", value="mensal", children=[
                html.Div(className="cartao", children=[dcc.Graph(id="fig-mensal")]),
                html.Div(className="cartao", children=[dcc.Graph(id="fig-clim")])]),
            dcc.Tab(label="Montante x jusante", value="mj", children=[
                html.Div(className="cartao", children=[
                    html.Div([html.Span("Estacao de jusante: ", style={"fontSize": "13px"}),
                              dcc.Dropdown(id="mj-jus", options=[{"label": dados.nome(c), "value": c} for c in jusantes],
                                           value=jusantes[0] if jusantes else None, clearable=False,
                                           style={"width": "340px", "display": "inline-block"})]),
                    html.Div("Regra: a vazao de jusante tende a ser maior que a soma das montantes (defasada pelo "
                             "tempo de viagem). Violacoes indicam anomalia em ALGUMA das estacoes envolvidas.",
                             className="ajuda"),
                    dcc.Graph(id="fig-mj")]),
                html.Div(className="cartao", children=[dcc.Graph(id="fig-mj-disp")])]),
            dcc.Tab(label="Desempenho do modelo", value="desemp", children=[
                html.Div(id="tab-metricas", className="cartao"),
                html.Div(style={"display": "flex", "gap": "10px"}, children=[
                    html.Div(className="cartao", style={"flex": 1}, children=[dcc.Graph(id="fig-perda")]),
                    html.Div(className="cartao", style={"flex": 1}, children=[dcc.Graph(id="fig-obsprev")])])]),
            dcc.Tab(label="Info do metodo", value="info", children=[
                html.Div(className="cartao", children=[html.Pre(id="info-metodo")])]),
        ]),
    ])
    app.layout = html.Div(className="raiz", children=[lateral, principal])

    # ------------------------------------------------------------------ callbacks
    @app.callback(Output("estacoes", "value"), Input("lk-todas", "n_clicks"), Input("lk-uma", "n_clicks"),
                  prevent_initial_call=True)
    def _marcar(_a, _b):
        return codigos if ctx.triggered_id == "lk-todas" else codigos[:1]

    @app.callback(Output("painel-modelo", "children"), Output("painel-det-metodo", "children"),
                  Output("aviso-metodo", "children"), Output("modo", "options"), Input("metodo", "value"))
    def _painel(mid):
        m = REGISTRO[mid]
        a = E["analise"]
        val = a.parametros if (a is not None and a.metodo_id == mid) else \
            ((cfg.get("parametros_metodo") or {}).get(mid) or {})
        mod = [_campo(p, "par", val.get(p.id)) for p in m.parametros if p.grupo == "modelo"]
        det = [_campo(p, "par", val.get(p.id)) for p in m.parametros if p.grupo == "deteccao"]
        opcoes = [{"label": " individual (1 modelo por estacao)", "value": "individual"},
                  {"label": " grupo (1 modelo global)", "value": "grupo", "disabled": not m.suporta_grupo}]
        return mod, det, m.aviso or "", opcoes

    def _coletar(mid, ids_par, vals_par, ids_det, vals_det):
        m = REGISTRO[mid]
        return (_ler_valores(ids_par, vals_par, m.parametros),
                _ler_valores(ids_det, vals_det, PARAMETROS_DETECCAO))

    @app.callback(Output("progresso", "children"), Output("btn-treinar", "disabled"),
                  Output("btn-calibrar", "disabled"), Output("btn-reaplicar", "disabled"),
                  Input("btn-treinar", "n_clicks"), Input("btn-reaplicar", "n_clicks"),
                  Input("btn-calibrar", "n_clicks"), Input("btn-carregar", "n_clicks"),
                  State("metodo", "value"), State("modo", "value"), State("estacoes", "value"),
                  State({"type": "par", "id": ALL}, "id"), State({"type": "par", "id": ALL}, "value"),
                  State({"type": "det", "id": ALL}, "id"), State({"type": "det", "id": ALL}, "value"),
                  State("foco", "value"), State("cal-obj", "value"), State("cal-n", "value"),
                  State("salvas", "value"), prevent_initial_call=True)
    def _acoes(_t, _r, _c, _l, mid, modo, sel, ids_p, vals_p, ids_d, vals_d, foco, cal_obj, cal_n, arq):
        if E["rodando"]:
            return "Aguarde: ha' uma tarefa em andamento.", True, True, True
        par, det = _coletar(mid, ids_p, vals_p, ids_d, vals_d)
        gat = ctx.triggered_id
        if gat == "btn-treinar":
            alvo = codigos if modo == "grupo" else [c for c in codigos if c in (sel or [])] or codigos[:1]

            def tarefa():
                a = executar(dados, mid, alvo, par, modo, det, progresso=progresso)
                nome = f"{mid}_{a.modo}_{datetime.now():%Y%m%d_%H%M%S}.pt"
                E["msg"] = "salvando..."
                a.salvar(os.path.join(pasta_res, nome))
                with trava:
                    E["analise"] = a
                    E["versao"] += 1
                E["msg"] = f"pronto: {nome}"
            E["frac"], E["msg"] = 0.0, "iniciando treino..."
            em_thread(tarefa)
        elif gat == "btn-reaplicar":
            a = E["analise"]
            if a is None:
                return "Nada para reaplicar: treine ou carregue uma analise.", False, False, False
            m = REGISTRO[a.metodo_id]
            pm = {k: v for k, v in par.items() if k in {p.id for p in m.parametros if p.grupo == "deteccao"}}

            def tarefa():
                novo = repontuar(a, dados, det, pm if mid == a.metodo_id else None)
                with trava:
                    E["analise"] = novo
                    E["versao"] += 1
                E["msg"] = "deteccao reaplicada"
            E["msg"] = "reaplicando..."
            em_thread(tarefa)
        elif gat == "btn-calibrar":
            a = E["analise"]
            if a is None or foco not in a.resultados:
                return "Calibracao: treine/carregue uma analise que inclua a estacao foco.", False, False, False
            from .calibracao import calibrar_deteccao

            def tarefa():
                r = calibrar_deteccao(a, dados, foco, cal_obj, int(cal_n or 30), progresso=progresso)
                novo = repontuar(a, dados, r["parametros_deteccao"], r["parametros_metodo"])
                with trava:
                    E["cal"] = r
                    E["cal_versao"] += 1
                    E["analise"] = novo
                    E["versao"] += 1
                E["msg"] = f"calibracao concluida: {cal_obj} = {r['valor']:.3f}"
            E["msg"] = "calibrando..."
            em_thread(tarefa)
        elif gat == "btn-carregar":
            if not arq:
                return "Escolha um arquivo salvo.", False, False, False
            a_nova = Analise.carregar(arq)
            if not compativel(a_nova):
                return (f"{os.path.basename(arq)} e' de outra escala de tempo (passo {a_nova.passo()}); "
                        f"este app esta' em escala {escala}."), False, False, False
            with trava:
                E["analise"] = a_nova
                E["versao"] += 1
            E["msg"] = f"carregado: {os.path.basename(arq)}"
        return E["msg"], E["rodando"], E["rodando"], E["rodando"]

    @app.callback(Output("versao", "data"), Output("cal-versao", "data"), Output("progresso", "children",
                                                                                   allow_duplicate=True),
                  Output("btn-treinar", "disabled", allow_duplicate=True),
                  Output("btn-calibrar", "disabled", allow_duplicate=True),
                  Output("btn-reaplicar", "disabled", allow_duplicate=True),
                  Output("salvas", "options"),
                  Input("relogio", "n_intervals"), State("versao", "data"), State("cal-versao", "data"),
                  prevent_initial_call=True)
    def _relogio(_n, v, cv):
        msg = E["msg"]
        if E["rodando"]:
            msg = f"[{100 * E['frac']:.0f}%] {E['msg']}"
        if E["erro"]:
            msg = "ERRO: " + E["erro"]
        nv = E["versao"] if E["versao"] != v else no_update
        ncv = E["cal_versao"] if E["cal_versao"] != cv else no_update
        opc = salvas() if nv is not no_update else no_update
        r = E["rodando"]
        return nv, ncv, msg, r, r, r, opc

    @app.callback(Output({"type": "det", "id": ALL}, "value"), Output("cal-res", "children"),
                  Output("cal-res", "style"), Input("cal-versao", "data"),
                  State({"type": "det", "id": ALL}, "id"), State({"type": "det", "id": ALL}, "value"),
                  prevent_initial_call=True)
    def _aplicar_cal(_cv, ids, vals):
        r = E["cal"]
        if r is None:
            return vals, no_update, no_update
        novos = []
        tipos = {p.id: p.tipo for p in PARAMETROS_DETECCAO}
        for i, v in zip(ids, vals):
            x = r["parametros_deteccao"].get(i["id"], v)
            if tipos.get(i["id"]) == "int":
                x = int(x)
            elif tipos.get(i["id"]) == "float":
                x = round(float(x), 5)
            novos.append(x)
        pm = ", ".join(f"{k}={v}" for k, v in r["parametros_metodo"].items())
        txt = [html.B(f"Melhor {r['objetivo']} = {r['valor']:.3f}"), html.Br(),
               f"estacao {r['codigo']} | {len(r['tabela'])} tentativas | {r['n_injetadas']} passos injetados",
               html.Br(), f"metodo: {pm}" if pm else "",
               html.Div("Os campos de deteccao foram atualizados e a deteccao foi reaplicada.", className="ajuda")]
        return novos, txt, {"display": "block"}

    def _an():
        return E["analise"]

    @app.callback(Output("fig-mapa", "figure"), Output("tab-resumo", "children"),
                  Input("versao", "data"), Input("foco", "value"), Input("mapa-metrica", "value"),
                  Input("mapa-fundo", "value"), Input("mapa-enquadre", "value"))
    def _mapa(_v, foco, met, fundo, enq):
        a = _an()
        fig = G.mapa(dados, a, foco, met, fundo, enq)
        if a is None:
            return fig, html.Div("Sem analise ainda. Ajuste os parametros e clique em 'Treinar e detectar'.",
                                 className="ajuda")
        tab = tabela_metricas(a.resultados, "teste")
        tab.insert(1, "Nome", [dados.estacoes.loc[c, "nome"] if c in dados.estacoes.index else c for c in tab["Estacao"]])
        tab.insert(2, "Area (km2)", [round(float(dados.estacoes.loc[c, "area_km2"]))
                                     if c in dados.estacoes.index and pd.notna(dados.estacoes.loc[c, "area_km2"])
                                     else np.nan for c in tab["Estacao"]])
        return fig, [html.Div(f"Resumo no periodo de TESTE - {a.rotulo}", style={"fontWeight": 600, "fontSize": "13px"}),
                     dash_table.DataTable(tab.to_dict("records"), [{"name": c, "id": c} for c in tab.columns],
                                          style_cell={"fontSize": "12px", "padding": "4px"},
                                          style_header={"fontWeight": 600, "backgroundColor": "#eef4fc"},
                                          sort_action="native")]

    @app.callback(Output("ficha", "children"), Input("foco", "value"), Input("versao", "data"))
    def _ficha(foco, _v):
        from .clima import ficha
        f = ficha(dados, foco, _an())

        def fmt(v):
            if isinstance(v, (int, np.integer)):
                return f"{v:,}".replace(",", ".")
            if isinstance(v, (float, np.floating)):
                if not np.isfinite(v):
                    return "-"
                return f"{v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".") if abs(v) < 1e5 else f"{v:,.0f}"
            return str(v)
        linhas_id = [("Area de drenagem (km2)", fmt(f["area_km2"])), ("Periodo com vazao", f["periodo"]),
                     ("Completude da vazao", f"{fmt(f['completude_vazao_pct'])} %"),
                     ("Montante", ", ".join(f["montantes"]) or "-"), ("Jusante", f["jusante"] or "exutorio")]
        linhas_ind = [(k, fmt(v)) for k, v in f["indices"].items()]
        var = f["variaveis"]
        linhas_var = [(r["variavel"], f"{fmt(r['valor'])} {r['unidade']}".strip() + f"  ({r['descricao']})")
                      for _, r in var.iterrows()] if len(var) else []

        def tabela(linhas):
            return html.Table([html.Tr([html.Td(k, style={"color": "#52514e", "padding": "2px 8px 2px 0"}),
                                        html.Td(v, style={"fontWeight": 600})]) for k, v in linhas],
                              style={"width": "100%", "borderCollapse": "collapse"})
        return html.Div(className="cartao", style={"margin": 0}, children=[
            html.Div(f"Ficha da bacia - {f['nome']}", style={"fontWeight": 700, "fontSize": "14px",
                                                               "color": "#0d366b", "marginBottom": "6px"}),
            tabela(linhas_id),
            html.Div("Hidrologia e clima", style={"fontWeight": 600, "margin": "8px 0 4px 0"}),
            tabela(linhas_ind),
            dcc.Graph(figure=G.grafico_ficha(f), config={"displayModeBar": False}),
            html.Details([html.Summary("todas as variaveis do GEE"), tabela(linhas_var)]),
        ])

    @app.callback(Output("foco", "value"), Input("fig-mapa", "clickData"), Input("fig-calor", "clickData"),
                  prevent_initial_call=True)
    def _clique_mapa(cm, cc):
        if ctx.triggered_id == "fig-mapa" and cm:
            pt = cm["points"][0]
            cd = pt.get("location") or pt.get("customdata")
            if isinstance(cd, list):
                cd = cd[0]
            if cd in codigos:
                return cd
        if ctx.triggered_id == "fig-calor" and cc:
            nome = cc["points"][0]["y"]
            for c in codigos:
                if dados.nome(c) == nome:
                    return c
        return no_update

    @app.callback(Output("zoom", "data"), Output("abas", "value"), Output("foco", "value", allow_duplicate=True),
                  Input("tab-ev", "active_cell"), Input("fig-calor", "clickData"), State("tab-ev", "derived_viewport_data"),
                  prevent_initial_call=True)
    def _zoom(cel, cc, linhas):
        if ctx.triggered_id == "tab-ev" and cel and linhas:
            lin = linhas[cel["row"]]
            ini, fim = pd.Timestamp(lin["inicio"]), pd.Timestamp(lin["fim"])
            pad = max((fim - ini) * 3, pd.Timedelta(days=20))
            return [str(ini - pad), str(fim + pad)], "serie", lin["estacao"]
        if ctx.triggered_id == "fig-calor" and cc:
            x = pd.Timestamp(cc["points"][0]["x"])
            return [str(x - pd.Timedelta(days=15)), str(x + pd.offsets.MonthEnd(1) + pd.Timedelta(days=15))], \
                "serie", no_update
        return no_update, no_update, no_update

    @app.callback(Output("fig-serie", "figure"), Input("versao", "data"), Input("foco", "value"),
                  Input("zoom", "data"), Input("ver-gabarito", "value"))
    def _serie(_v, foco, zoom, gab):
        return G.serie(dados, _an(), foco, zoom, bool(gab))

    @app.callback(Output("fig-todas", "figure"), Input("versao", "data"), Input("estacoes", "value"),
                  Input("todas-camadas", "value"), Input("todas-evapo", "value"), Input("zoom", "data"),
                  Input("todas-layout", "value"), Input("todas-unidade", "value"))
    def _todas(_v, sel, camadas, evapo, zoom, layout, unidade):
        cods = [c for c in codigos if c in (sel or [])]
        if layout == "empilhadas":
            return G.todas_estacoes(dados, _an(), cods, camadas, evapo, zoom)
        return G.vazoes_sobrepostas(dados, _an(), cods, camadas, evapo, zoom, unidade)

    @app.callback(Output("fig-calor", "figure"), Output("tab-eventos", "children"),
                  Input("versao", "data"), Input("estacoes", "value"))
    def _regioes(_v, sel):
        a = _an()
        if a is None:
            return G.vazio(), ""
        fig = G.calor(dados, a, [c for c in a.codigos if c in (sel or a.codigos)] or a.codigos)
        ev = a.tabela_eventos()
        if len(ev):
            ev = ev.copy()
            ev["inicio"] = ev["inicio"].astype(str)
            ev["fim"] = ev["fim"].astype(str)
            for c in [c for c in ev.columns if c.startswith("p_")]:
                ev[c] = ev[c].round(4)
        tab = dash_table.DataTable(ev.to_dict("records"), [{"name": c, "id": c} for c in ev.columns], id="tab-ev",
                                   page_size=15, sort_action="native", filter_action="native",
                                   style_cell={"fontSize": "12px", "padding": "4px"},
                                   style_header={"fontWeight": 600, "backgroundColor": "#eef4fc"})
        return fig, tab

    @app.callback(Output("fig-mensal", "figure"), Output("fig-clim", "figure"), Input("versao", "data"),
                  Input("foco", "value"), Input("estacoes", "value"))
    def _mensal(_v, foco, sel):
        return G.mensal(dados, _an(), foco), G.climatologia(dados, _an(), foco, sel)

    @app.callback(Output("fig-mj", "figure"), Output("fig-mj-disp", "figure"), Input("versao", "data"),
                  Input("mj-jus", "value"), State({"type": "det", "id": ALL}, "id"),
                  State({"type": "det", "id": ALL}, "value"))
    def _mj(_v, jus, ids, vals):
        if not jus:
            return G.vazio("Nenhuma estacao tem montantes cadastradas (preencha codigo_jusante em estacoes.csv)."), \
                G.vazio("")
        det = padroes_deteccao()
        det.update(_ler_valores(ids, vals, PARAMETROS_DETECCAO))
        a = _an()
        return (G.montante_jusante(dados, a, jus, det["tolerancia_espacial"]),
                G.dispersao_montante_jusante(dados, a, jus, det["tolerancia_espacial"]))

    @app.callback(Output("tab-metricas", "children"), Output("fig-perda", "figure"), Output("fig-obsprev", "figure"),
                  Input("versao", "data"), Input("foco", "value"))
    def _desemp(_v, foco):
        a = _an()
        if a is None:
            return "", G.vazio(), G.vazio()
        linhas = []
        for c, r in a.resultados.items():
            for cj in ["treino", "validacao", "teste"]:
                s = r.serie[r.serie["conjunto"] == cj]
                if not len(s):
                    continue
                m = metricas_previsao(s["vazao"], s["previsto"])
                linhas.append({"Estacao": c, "Conjunto": cj, **{k: round(v, 4) for k, v in m.items()},
                               "Classe NSE": classificar_nse(m["NSE"])})
        tab = pd.DataFrame(linhas)
        nota = html.Div("NSE/R2 na escala do artigo: >0.75 muito bom | 0.65-0.75 bom | 0.5-0.65 aceitavel. "
                        "As metricas comparam com a serie OBSERVADA, que contem as anomalias.", className="ajuda")
        return ([html.Div("Metricas de previsao (Park et al., 2022)", style={"fontWeight": 600, "fontSize": "13px"}),
                 dash_table.DataTable(tab.to_dict("records"), [{"name": c, "id": c} for c in tab.columns],
                                      style_cell={"fontSize": "12px", "padding": "4px"}, sort_action="native",
                                      style_header={"fontWeight": 600, "backgroundColor": "#eef4fc"}), nota],
                G.curvas_perda(a), G.obs_prev(a, foco))

    @app.callback(Output("info-metodo", "children"), Input("versao", "data"), Input("metodo", "value"))
    def _info(_v, mid):
        a = _an()
        txt = REGISTRO[mid].descrever()
        if a is not None:
            txt += f"\n\n--- Analise atual: {a.rotulo} ---\nParametros: {a.parametros}\nDeteccao: {a.parametros_deteccao}\n"
            info = a.estado.info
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

    @app.callback(Output("dl-csv", "data"), Input("btn-csv", "n_clicks"), State("estacoes", "value"),
                  prevent_initial_call=True)
    def _csv(_n, sel):
        a = _an()
        if a is None:
            return no_update
        partes = [r.serie.assign(estacao=c) for c, r in a.resultados.items() if c in (sel or a.codigos)]
        df = pd.concat(partes).reset_index().rename(columns={"index": "tempo"})
        return dcc.send_data_frame(df.to_csv, f"anomalias_{a.metodo_id}_{a.modo}_{datetime.now():%Y%m%d}.csv",
                                   index=False)

    @app.callback(Output("dl-ev", "data"), Input("btn-ev", "n_clicks"), prevent_initial_call=True)
    def _ev(_n):
        a = _an()
        if a is None:
            return no_update
        return dcc.send_data_frame(a.tabela_eventos().to_csv, f"regioes_anomalas_{a.metodo_id}_{datetime.now():%Y%m%d}.csv",
                                   index=False)

    @app.callback(Output("dl-xlsx", "data"), Output("btn-xlsx", "n_clicks"), Input("btn-xlsx", "n_clicks"),
                  State("estacoes", "value"), prevent_initial_call=True)
    def _xlsx(n, sel):
        a = _an()
        if a is None or not n:
            return no_update, no_update
        from .relatorio import exportar_eventos_excel
        conteudo = exportar_eventos_excel(a, dados, codigos=[c for c in a.codigos if c in (sel or a.codigos)])
        nome = f"eventos_anomalos_{a.metodo_id}_{a.modo}_{datetime.now():%Y%m%d_%H%M}.xlsx"
        return dcc.send_bytes(conteudo, nome), 0

    app._estado = E  # acesso para depuracao/notebook
    return app
