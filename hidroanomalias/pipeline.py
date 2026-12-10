"""
Pipeline: metodo -> probabilidade do metodo -> + consistencia montante/jusante
-> probabilidade final -> regioes anomalas (eventos).

    analise = executar(dados, "lstm", codigos, parametros, modo="individual")
    analise.resultados["99000030"].serie      # DataFrame por instante
    analise.resultados["99000030"].eventos    # regioes com alta probabilidade
    analise = repontuar(analise, dados, {"limiar": 0.995})   # sem retreinar
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from .metodos import REGISTRO
from .metodos.base import EstadoAjuste, Parametro
from .probabilidade import extrair_eventos, mascara_eventos, noisy_or, suavizar
from .topologia import probabilidade_espacial

# parametros de pos-processamento, comuns a todos os metodos (nao exigem retreino)
PARAMETROS_DETECCAO = [
    Parametro("limiar", "Limiar de probabilidade", 0.99, "float", 0.8, 0.9999, 0.001, grupo="deteccao",
              ajuda="p >= limiar vira anomalia (0.99 ~ fora do intervalo de 99%)"),
    Parametro("peso_espacial", "Peso da regra montante<jusante", 1.0, "float", 0.0, 1.0, 0.05, grupo="deteccao",
              ajuda="0 = ignora a regra; 1 = violacao forte basta para sinalizar"),
    Parametro("tolerancia_espacial", "Tolerancia montante/jusante", 0.10, "float", 0.0, 0.5, 0.01,
              grupo="deteccao", ajuda="aceita Q_jus ate' (1-tol) x soma Q_mont (erro de medicao, captacoes)"),
    Parametro("balizamento", "Balizamento pelas estacoes vizinhas", "confirmar", "escolha",
              opcoes=["nenhum", "atribuir", "confirmar"], grupo="deteccao",
              ajuda="atribuir = a violacao montante/jusante vai so' para a estacao que se descolou das vizinhas; "
                    "confirmar = alem disso, alarme do LSTM so' vale se a estacao tambem se descolar das vizinhas "
                    "(evita marcar todas numa cheia real)"),
    Parametro("peso_regional", "Peso do desvio em relacao 'as vizinhas (evidencia extra)", 0.0, "float",
              0.0, 1.0, 0.05, grupo="deteccao",
              ajuda="0 = vizinhas so' atribuem/confirmam; >0 = estacao descolada das vizinhas tambem gera alarme "
                    "(cuidado: desvios persistentes, como mudanca de curva-chave, viram regioes longas)"),
    Parametro("limiar_confirmacao", "Limiar p/ confirmar pelas vizinhas", 0.9, "float", 0.5, 0.999, 0.01,
              grupo="deteccao", ajuda="modo confirmar: p_regional minima para manter o alarme do LSTM"),
    Parametro("peso_regras", "Peso das regras fisicas (travado/negativo)", 1.0, "float", 0.0, 1.0, 0.05,
              grupo="deteccao", ajuda="o LSTM autorregressivo nao ve' sensor travado; esta regra ve'"),
    Parametro("travado_dias", "Valor repetido por >= (dias) = travado", 3.0, "float", 0.5, 30.0, 0.5,
              grupo="deteccao"),
    Parametro("zero_e_anomalia", "Vazao zero e' anomalia (rio perene)", False, "bool", grupo="deteccao",
              ajuda="deixe desligado em rios intermitentes (semiarido)"),
    Parametro("suavizacao", "Suavizacao da probabilidade (passos)", 1, "int", 1, 15, 1, grupo="deteccao"),
    Parametro("duracao_minima", "Duracao minima da regiao (passos)", 1, "int", 1, 30, 1, grupo="deteccao"),
    Parametro("intervalo_fusao", "Fundir regioes separadas por ate' (passos)", 2, "int", 0, 30, 1,
              grupo="deteccao"),
]


def padroes_deteccao() -> Dict[str, Any]:
    return {p.id: p.padrao for p in PARAMETROS_DETECCAO}


@dataclass
class ResultadoEstacao:
    codigo: str
    serie: pd.DataFrame
    eventos: pd.DataFrame


@dataclass
class Analise:
    metodo_id: str
    modo: str
    codigos: List[str]
    parametros: Dict[str, Any]
    parametros_deteccao: Dict[str, Any]
    estado: EstadoAjuste
    resultados: Dict[str, ResultadoEstacao] = field(default_factory=dict)
    consistencia: Dict[str, pd.DataFrame] = field(default_factory=dict)
    criado_em: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M"))

    @property
    def rotulo(self) -> str:
        return f"{REGISTRO[self.metodo_id].nome} | {self.modo} | {self.criado_em}"

    def salvar(self, caminho: str):
        """Salva num formato PORTAVEL: so' numeros, textos, listas e tensores do PyTorch
        (nada de objetos do pandas/numpy), para abrir em qualquer versao do pandas/numpy."""
        import torch
        from .portavel import para_portavel
        os.makedirs(os.path.dirname(os.path.abspath(caminho)), exist_ok=True)
        pacote = {"__formato__": "hidroanomalias-portavel", "versao": 1,
                  "metodo_id": self.metodo_id, "modo": self.modo, "codigos": list(self.codigos),
                  "parametros": self.parametros, "parametros_deteccao": self.parametros_deteccao,
                  "criado_em": self.criado_em,
                  "estado": {"metodo_id": self.estado.metodo_id, "parametros": self.estado.parametros,
                             "modo": self.estado.modo, "codigos": list(self.estado.codigos),
                             "conteudo": self.estado.conteudo, "info": self.estado.info},
                  "resultados": {c: {"serie": r.serie, "eventos": r.eventos} for c, r in self.resultados.items()},
                  "consistencia": self.consistencia}
        torch.save(para_portavel(pacote, self.estado.parametros), caminho)

    @staticmethod
    def carregar(caminho: str) -> "Analise":
        import torch
        obj = torch.load(caminho, map_location="cpu", weights_only=False)
        if isinstance(obj, Analise):          # formato antigo (depende da versao do pandas)
            return obj
        if not (isinstance(obj, dict) and obj.get("__formato__") == "hidroanomalias-portavel"):
            raise ValueError(f"{caminho} nao e' uma analise do hidroanomalias")
        from .portavel import de_portavel
        o = de_portavel(obj)
        e = o["estado"]
        estado = EstadoAjuste(e["metodo_id"], e["parametros"], e["modo"], e["codigos"], e["conteudo"], e["info"])
        res = {c: ResultadoEstacao(c, r["serie"], r["eventos"]) for c, r in o["resultados"].items()}
        return Analise(o["metodo_id"], o["modo"], o["codigos"], o["parametros"], o["parametros_deteccao"],
                       estado, res, o["consistencia"], o["criado_em"])

    def passo(self):
        """passo de tempo da analise (1 dia, 1 hora...)."""
        for r in self.resultados.values():
            idx = r.serie.index
            if len(idx) > 2:
                return pd.Series(idx).diff().median()
        return None

    def tabela_eventos(self) -> pd.DataFrame:
        partes = []
        for cod, r in self.resultados.items():
            if len(r.eventos):
                partes.append(r.eventos.assign(estacao=cod))
        if not partes:
            return pd.DataFrame(columns=["estacao", "inicio", "fim", "passos", "p_max", "p_media", "tipo"])
        df = pd.concat(partes, ignore_index=True)
        # quantas OUTRAS estacoes tem uma regiao anomala sobreposta (+-1 dia)? Regioes
        # simultaneas em varias estacoes sugerem evento hidrologico real nao previsto
        # (ou falha regional da forcante), nao defeito de um sensor isolado.
        folga = pd.Timedelta(days=1)
        sim = []
        for _, e in df.iterrows():
            outras = df[(df["estacao"] != e["estacao"]) & (df["inicio"] <= e["fim"] + folga) &
                        (df["fim"] >= e["inicio"] - folga)]["estacao"].unique()
            sim.append(len(outras))
        df["outras_estacoes_simultaneas"] = sim
        cols = ["estacao"] + [c for c in df.columns if c != "estacao"]
        return df[cols].sort_values("p_max", ascending=False).reset_index(drop=True)


def probabilidade_regras(q: pd.Series, freq: str, travado_dias: float, zero_e_anomalia: bool) -> pd.Series:
    """Regras fisicas simples: valor repetido por muito tempo (sensor travado) e
    vazao negativa (ou zero, se o rio for perene). Devolve 0/1 (NaN onde falta dado)."""
    from .dados import passos_por_dia
    n_min = max(2, int(round(travado_dias * passos_por_dia(freq))))
    grupo = (q != q.shift()).cumsum()
    tam = q.groupby(grupo).transform("size")
    travado = (tam >= n_min) & q.notna()
    ruim = q < 0
    if zero_e_anomalia:
        ruim |= q == 0
    p = (travado | ruim).astype(float)
    p[q.isna()] = np.nan
    return p


def _tipo_evento(serie: pd.DataFrame, ini, fim) -> str:
    t = serie.loc[ini:fim]
    q = t["vazao"]
    if q.notna().sum() == 0:
        return "falha"
    if (q.fillna(-1) <= 0).mean() > 0.5:
        return "zero/negativo"
    if t["p_regras"].max() >= 1 and (q.fillna(-1) < 0).mean() <= 0.5:
        return "valor travado"
    if (q < 0).any():
        return "zero/negativo"
    pm, pe = t["p_metodo"].max(), t["p_espacial"].max()
    if pe > 0.5 and (not np.isfinite(pm) or pe > pm):
        return "inconsistencia montante-jusante"
    if "p_regional" in t and t["p_regional"].max() > 0.99 and not (pm > 0.99):
        return "descolada das vizinhas"
    acima = (q > t["hi"]).mean()
    abaixo = (q < t["lo"]).mean()
    if acima >= abaixo:
        return "pico/acima do esperado" if len(q) <= 3 else "acima do esperado"
    return "queda/abaixo do esperado"


def combinar(dados, saida_metodo: Dict[str, pd.DataFrame], codigos: List[str], det: Dict[str, Any],
             vazao: Optional[Dict[str, pd.Series]] = None):
    """Junta a probabilidade do metodo com a espacial e extrai eventos."""
    vazao = vazao or dados.vazao
    det = {**padroes_deteccao(), **det}   # analises antigas nao tem os parametros novos
    bal = det["balizamento"]
    reg = {}
    if bal != "nenhum":
        from .regional import balizamento_regional
        treino = {c: (saida_metodo[c]["conjunto"] != "teste").reindex(vazao[c].index).fillna(False).values
                  for c in codigos if c in saida_metodo}
        try:
            reg = balizamento_regional(dados, dados.codigos, treino, vazao=vazao)
        except Exception as ex:  # nao derruba a analise se faltar vizinha
            print(f"[aviso] balizamento regional desligado: {ex}")
            reg = {}
    if det["peso_espacial"] > 0:
        p_esp, pares = probabilidade_espacial(dados, det["tolerancia_espacial"], vazao=vazao,
                                              z_regional={c: r["z_regional"] for c, r in reg.items()} or None)
    else:
        p_esp, pares = {}, {}
    resultados = {}
    for cod in codigos:
        s = saida_metodo[cod].copy()
        s.insert(0, "vazao", vazao[cod].reindex(s.index))
        s["p_espacial"] = p_esp.get(cod, pd.Series(np.nan, index=s.index)).reindex(s.index)
        s["p_regras"] = probabilidade_regras(s["vazao"], dados.freq, det["travado_dias"], det["zero_e_anomalia"]) \
            if det["peso_regras"] > 0 else np.nan
        if cod in reg:
            s["q_ref"] = reg[cod]["q_ref"].reindex(s.index)
            s["p_regional"] = reg[cod]["p_regional"].reindex(s.index)
        else:
            s["q_ref"] = np.nan
            s["p_regional"] = np.nan
        p_met = s["p_metodo"].values
        if bal == "confirmar" and cod in reg:
            # alarme do LSTM so' vale se a estacao tambem se descola das vizinhas;
            # senao fica limitado ao proprio p_regional (evento comum a todas = real)
            pr = s["p_regional"].values
            confirma = np.nan_to_num(pr) >= det["limiar_confirmacao"]
            p_met = np.where(confirma | np.isnan(pr), p_met, np.fmin(p_met, np.nan_to_num(pr)))
        s["p_metodo_confirmado"] = p_met
        p = pd.Series(noisy_or(p_met, s["p_espacial"].values, s["p_regras"].values,
                               s["p_regional"].values if bal != "nenhum" else np.zeros(len(s)),
                               pesos=[1.0, det["peso_espacial"], det["peso_regras"], det.get("peso_regional", 1.0)]),
                      index=s.index)
        p[s["p_metodo"].isna() & s["p_espacial"].isna() & s["vazao"].isna()] = np.nan
        s["p_anomalia"] = suavizar(p, det["suavizacao"])
        ev = extrair_eventos(s["p_anomalia"], det["limiar"], det["duracao_minima"], det["intervalo_fusao"],
                             extra=s[["p_metodo", "p_espacial", "p_regras", "p_regional"]].rename(
                                 columns={"p_metodo": "p_metodo_max", "p_espacial": "p_espacial_max",
                                          "p_regras": "p_regras_max", "p_regional": "p_regional_max"}))
        if len(ev):
            ev["tipo"] = [_tipo_evento(s, a, b) for a, b in zip(ev["inicio"], ev["fim"])]
            ev["conjunto"] = [s.loc[a, "conjunto"] for a in ev["inicio"]]
        s["anomalia"] = mascara_eventos(s.index, ev)
        expr = dados.cfg["vazao"].get("indicador_suspeito")
        ind = getattr(dados, "indicadores", {}).get(cod)
        if expr and ind is not None:
            try:
                s["indicador"] = ind.reindex(s.index).eval(expr).fillna(False).astype(bool)
            except Exception as ex:
                print(f"[aviso] indicador_suspeito '{expr}' invalido: {ex}")
        if cod in getattr(dados, "gabarito", {}):
            s["gabarito"] = dados.gabarito[cod].reindex(s.index)
        resultados[cod] = ResultadoEstacao(cod, s, ev)
    return resultados, pares


def executar(dados, metodo_id: str, codigos: Optional[List[str]] = None, parametros: Optional[dict] = None,
             modo: str = "individual", parametros_deteccao: Optional[dict] = None,
             progresso: Optional[Callable[[float, str], None]] = None) -> Analise:
    metodo = REGISTRO[metodo_id]
    codigos = list(codigos or dados.codigos)
    if modo == "grupo" and not metodo.suporta_grupo:
        modo = "individual"
    det = padroes_deteccao()
    det.update(dados.cfg.get("parametros_deteccao") or {})       # padroes do config (p.ex. horario)
    det.update(parametros_deteccao or {})
    p = metodo.completar({**((dados.cfg.get("parametros_metodo") or {}).get(metodo_id) or {}), **(parametros or {})})
    estado = metodo.ajustar(dados, codigos, p, modo=modo, progresso=progresso)
    saida = metodo.pontuar(estado, dados, codigos, nivel=det["limiar"])
    resultados, pares = combinar(dados, saida, codigos, det)
    return Analise(metodo_id, modo, codigos, p, det, estado, resultados, pares)


def repontuar(analise: Analise, dados, parametros_deteccao: Optional[dict] = None,
              parametros_metodo_deteccao: Optional[dict] = None) -> Analise:
    """Recalcula probabilidades/eventos com novos limiares SEM retreinar."""
    metodo = REGISTRO[analise.metodo_id]
    det = {**padroes_deteccao(), **analise.parametros_deteccao}
    det.update(parametros_deteccao or {})
    saida = metodo.pontuar(analise.estado, dados, analise.codigos, parametros=parametros_metodo_deteccao,
                           nivel=det["limiar"])
    resultados, pares = combinar(dados, saida, analise.codigos, det)
    p = dict(analise.parametros)
    p.update(parametros_metodo_deteccao or {})
    return Analise(analise.metodo_id, analise.modo, analise.codigos, p, det, analise.estado,
                   resultados, pares)
