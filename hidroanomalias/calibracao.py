"""
Calibracao SEM rotulos: injeta anomalias sinteticas (picos, degraus, deriva,
travamento, zeros) na serie OBSERVADA de uma estacao, no periodo de teste, e
procura os parametros que melhor as recuperam (busca aleatoria).

Duas escalas de custo:
  * calibrar_deteccao(): so' parametros de deteccao (limiar, pesos, suavizacao,
    MC-dropout, limpeza...) -- reaproveita o modelo treinado, segundos/minutos;
  * calibrar_modelo(): tambem hiperparametros da rede -- retreina a cada
    tentativa, caro (use GPU e poucas tentativas).

Observacao: a serie real ja' tem anomalias nao rotuladas; os pontos que o
modelo original ja' considerava muito suspeitos (p >= 0.999) ficam fora da
avaliacao para nao contarem como falso positivo.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from .metodos import REGISTRO
from .metricas import metricas_deteccao
from .pipeline import PARAMETROS_DETECCAO, Analise, combinar, executar

TIPOS = ("pico", "degrau", "deriva", "travado", "zero")


def injetar_anomalias(q: pd.Series, mascara_periodo: np.ndarray, n_eventos: int = 12, semente: int = 0,
                      tipos=TIPOS, passos_por_dia: float = 1.0):
    """Devolve (serie_com_anomalias, rotulo_bool, tipo_por_ponto)."""
    rng = np.random.default_rng(semente)
    q2 = q.copy()
    rot = np.zeros(len(q), bool)
    tipo = np.array([""] * len(q), dtype=object)
    candidatos = np.where(mascara_periodo & q.notna().values)[0]
    if len(candidatos) < 50:
        return q2, rot, tipo
    ppd = passos_por_dia
    dur = {"pico": (1, 3), "degrau": (10, 25), "deriva": (25, 45), "travado": (5, 15), "zero": (2, 5)}
    ocup = np.zeros(len(q), bool)
    v = q2.values.copy()
    for k in range(n_eventos):
        tp = tipos[k % len(tipos)]
        d = max(1, int(round(rng.integers(*dur[tp]) * (ppd if tp != "pico" else max(1, ppd / 6)))))
        for _ in range(100):
            i = int(rng.choice(candidatos))
            if i + d < len(v) and not ocup[max(0, i - d): i + 2 * d].any() and mascara_periodo[i:i + d].all():
                break
        else:
            continue
        sl = slice(i, i + d)
        if tp == "pico":
            v[sl] *= rng.uniform(2.5, 6)
        elif tp == "degrau":
            v[sl] *= rng.uniform(0.3, 0.6)
        elif tp == "deriva":
            v[sl] *= np.linspace(1, rng.uniform(0.35, 0.6), d)
        elif tp == "travado":
            v[sl] = v[i]
        elif tp == "zero":
            v[sl] = 0.0
        ocup[sl] = True
        rot[sl] = True
        tipo[sl] = tp
    q2[:] = v
    return q2, rot, tipo


def _sortear(param, rng):
    if param.opcoes:
        return param.opcoes[int(rng.integers(len(param.opcoes)))]
    if param.tipo == "bool":
        return bool(rng.integers(2))
    if param.tipo == "int":
        return int(rng.integers(int(param.minimo), int(param.maximo) + 1))
    lo, hi = float(param.minimo), float(param.maximo)
    if param.id.startswith("limiar"):  # limiares: amostra em escala log de (1 - p)
        return float(1 - 10 ** rng.uniform(np.log10(1 - hi), np.log10(1 - lo)))
    if param.id == "taxa_aprendizado":
        return float(10 ** rng.uniform(np.log10(lo), np.log10(hi)))
    v = rng.uniform(lo, hi)
    return float(round(v / param.passo) * param.passo) if param.passo else float(v)


def _avaliar(res, cod, rot, valido, mascara_periodo, objetivo):
    s = res[cod].serie
    m = mascara_periodo & valido
    md = metricas_deteccao(s["anomalia"].values[m], rot[m])
    return md[objetivo], md


def _preparar(analise_ou_dados, dados, codigo, n_eventos, semente):
    from .dados import passos_por_dia
    s0 = analise_ou_dados.resultados[codigo].serie
    teste = (s0["conjunto"] == "teste").values
    q_inj, rot, tipo = injetar_anomalias(dados.vazao[codigo], teste, n_eventos, semente,
                                         passos_por_dia=passos_por_dia(dados.freq))
    valido = ~(s0["p_anomalia"].fillna(0).values >= 0.999) | rot   # tira anomalias reais fortes
    vazao_mod = dict(dados.vazao)
    vazao_mod[codigo] = q_inj
    return teste, q_inj, rot, tipo, valido, vazao_mod


def calibrar_deteccao(analise: Analise, dados, codigo: str, objetivo: str = "F1", n_tentativas: int = 30,
                      n_eventos: int = 15, semente: int = 0, incluir_padrao: bool = True,
                      progresso: Optional[Callable[[float, str], None]] = None) -> Dict[str, Any]:
    metodo = REGISTRO[analise.metodo_id]
    rng = np.random.default_rng(semente)
    teste, q_inj, rot, tipo, valido, vazao_mod = _preparar(analise, dados, codigo, n_eventos, semente)
    p_met = [p for p in metodo.parametros if p.grupo == "deteccao" and p.calibravel]
    p_det = [p for p in PARAMETROS_DETECCAO if p.calibravel and p.tipo != "bool"]
    cache = {}
    linhas = []
    for k in range(n_tentativas):
        if k == 0 and incluir_padrao:
            pm = {p.id: analise.parametros.get(p.id, p.padrao) for p in p_met}
            pd_ = dict(analise.parametros_deteccao)
        else:
            pm = {p.id: _sortear(p, rng) for p in p_met}
            pd_ = dict(analise.parametros_deteccao)
            pd_.update({p.id: _sortear(p, rng) for p in p_det})
        # o limiar so' muda a faixa desenhada (lo/hi), nao o residuo: o cache ignora o limiar
        chave = tuple(sorted(pm.items()))
        if chave not in cache:
            cache[chave] = metodo.pontuar(analise.estado, dados, [codigo], vazao=vazao_mod,
                                          parametros=pm, nivel=0.99)
        res, _ = combinar(dados, cache[chave], [codigo], pd_, vazao=vazao_mod)
        val, md = _avaliar(res, codigo, rot, valido, teste, objetivo)
        linhas.append({**pm, **{p.id: pd_[p.id] for p in p_det}, objetivo: val,
                       "Precisao": md["Precisao"], "Revocacao": md["Revocacao"],
                       "Revocacao_evento": md["Revocacao_evento"]})
        if progresso:
            progresso((k + 1) / n_tentativas, f"tentativa {k + 1}/{n_tentativas}: {objetivo}={val:.3f}")
    tab = pd.DataFrame(linhas).sort_values(objetivo, ascending=False).reset_index(drop=True)
    melhor = tab.iloc[0].to_dict()
    return {"objetivo": objetivo, "valor": float(melhor[objetivo]), "tabela": tab,
            "parametros_metodo": {p.id: melhor[p.id] for p in p_met},
            "parametros_deteccao": {p.id: melhor[p.id] for p in p_det},
            "codigo": codigo, "n_injetadas": int(rot.sum()),
            "injecao": pd.DataFrame({"vazao_injetada": q_inj, "rotulo": rot, "tipo": tipo})}


def calibrar_modelo(dados, metodo_id: str, codigo: str, parametros_base: Optional[dict] = None,
                    modo: str = "individual", objetivo: str = "F1", n_tentativas: int = 8, n_eventos: int = 15,
                    semente: int = 0, ids: Optional[List[str]] = None,
                    progresso: Optional[Callable[[float, str], None]] = None) -> Dict[str, Any]:
    """Busca aleatoria tambem nos hiperparametros do modelo (retreina a cada tentativa).
    ids: quais parametros variar (padrao: os 'calibravel' do grupo 'modelo')."""
    metodo = REGISTRO[metodo_id]
    rng = np.random.default_rng(semente)
    base = metodo.completar(parametros_base)
    alvo = [p for p in metodo.parametros if p.grupo == "modelo" and p.calibravel and (ids is None or p.id in ids)]
    codigos = dados.codigos if modo == "grupo" else [codigo]
    linhas = []
    for k in range(n_tentativas):
        pars = dict(base)
        if k > 0:
            pars.update({p.id: _sortear(p, rng) for p in alvo})
        an = executar(dados, metodo_id, codigos, pars, modo)
        teste, q_inj, rot, tipo, valido, vazao_mod = _preparar(an, dados, codigo, n_eventos, semente)
        saida = metodo.pontuar(an.estado, dados, [codigo], vazao=vazao_mod, nivel=an.parametros_deteccao["limiar"])
        res, _ = combinar(dados, saida, [codigo], an.parametros_deteccao, vazao=vazao_mod)
        val, md = _avaliar(res, codigo, rot, valido, teste, objetivo)
        linhas.append({**{p.id: pars[p.id] for p in alvo}, objetivo: val, "Precisao": md["Precisao"],
                       "Revocacao": md["Revocacao"]})
        if progresso:
            progresso((k + 1) / n_tentativas, f"modelo {k + 1}/{n_tentativas}: {objetivo}={val:.3f}")
    tab = pd.DataFrame(linhas).sort_values(objetivo, ascending=False).reset_index(drop=True)
    melhor = tab.iloc[0].to_dict()
    return {"objetivo": objetivo, "valor": float(melhor[objetivo]), "tabela": tab,
            "parametros_metodo": {p.id: melhor[p.id] for p in alvo}, "codigo": codigo}
