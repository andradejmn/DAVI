"""
Consistencia espacial montante -> jusante.

Num rio sem grandes captacoes/reservatorios, a vazao de jusante tende a ser
MAIOR que a soma das vazoes de montante (defasada pelo tempo de viagem).
Quando Q_jus(t) < (1 - tolerancia) * soma Q_mont(t - defasagem), ha' indicio
de anomalia em ALGUMA das estacoes envolvidas (a regra sozinha nao diz qual;
o residuo do LSTM de cada estacao ajuda a apontar a culpada).

Estatistica: L = ln(Q_jus) - ln(soma Q_mont defasada). Esperado L >= ln(1-tol).
Violacao v = max(0, ln(1-tol) - L); p = 2*Phi(v / s) - 1, com s = desvio
robusto de L (a variabilidade natural da razao).
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from .probabilidade import prob_de_z, sigma_robusto


def estimar_defasagem(q_mont: pd.Series, q_jus: pd.Series, max_passos: int) -> int:
    """Defasagem (em passos) que maximiza a correlacao entre as variacoes de
    log-vazao de montante e jusante."""
    a = np.log(q_mont.clip(lower=1e-3)).diff()
    b = np.log(q_jus.clip(lower=1e-3)).diff()
    melhor, cmax = 0, -np.inf
    for k in range(0, max_passos + 1):
        c = a.shift(k).corr(b)
        if np.isfinite(c) and c > cmax:
            melhor, cmax = k, c
    return melhor


def consistencia_montante_jusante(dados, codigo_jusante: str, tolerancia: float = 0.05,
                                  defasagem: Optional[int] = None, max_defasagem_dias: float = 3.0,
                                  vazao: Optional[Dict[str, pd.Series]] = None) -> Optional[pd.DataFrame]:
    """Devolve DataFrame (indice = tempo) com q_jusante, q_montante (soma defasada),
    razao, p_violacao. None se a estacao nao tem montantes."""
    from .dados import passos_por_dia
    vazao = vazao or dados.vazao
    mont = dados.montantes(codigo_jusante)
    if not mont:
        return None
    qj = vazao[codigo_jusante]
    if defasagem is None:
        max_p = int(round(max_defasagem_dias * passos_por_dia(dados.freq)))
        soma_bruta = sum(vazao[m].reindex(qj.index) for m in mont)
        defasagem = estimar_defasagem(soma_bruta, qj, max_p)
    soma = sum(vazao[m].reindex(qj.index).shift(defasagem) for m in mont)
    L = np.log(qj.clip(lower=1e-3)) - np.log(soma.clip(lower=1e-3))
    lim = np.log(1 - tolerancia)
    s = sigma_robusto(L[L >= lim])
    v = (lim - L).clip(lower=0)
    p = pd.Series(prob_de_z(v / s), index=qj.index)
    p[v == 0] = 0.0
    p[L.isna()] = np.nan
    out = pd.DataFrame({"q_jusante": qj, "q_montante": soma, "razao": qj / soma, "p_violacao": p})
    out.attrs.update({"montantes": mont, "defasagem": defasagem, "tolerancia": tolerancia})
    return out


def probabilidade_espacial(dados, tolerancia: float = 0.05, vazao: Optional[Dict[str, pd.Series]] = None,
                           max_defasagem_dias: float = 3.0, z_regional: Optional[Dict[str, pd.Series]] = None):
    """Probabilidade espacial por estacao: maximo das violacoes em que a estacao
    participa (como jusante ou como uma das montantes). Devolve
    (dict codigo -> Series p, dict codigo_jusante -> DataFrame de consistencia).

    Com z_regional (desvio de cada estacao em relacao 'as vizinhas), a violacao
    e' ATRIBUIDA a quem mais se descolou: jusante com z muito negativo (abaixo
    do esperado) ou montante com z muito positivo (acima do esperado). Sem essa
    informacao (ou se ninguem se descolou), todas as envolvidas recebem a violacao."""
    vazao = vazao or dados.vazao
    pares = {}
    for cod in dados.codigos:
        r = consistencia_montante_jusante(dados, cod, tolerancia, vazao=vazao,
                                          max_defasagem_dias=max_defasagem_dias)
        if r is not None:
            pares[cod] = r
    p_est = {cod: pd.Series(np.nan, index=vazao[cod].index) for cod in dados.codigos}
    for jus, r in pares.items():
        envolvidas = [jus] + r.attrs["montantes"]
        lag = r.attrs["defasagem"]
        idx = r.index
        # culpa de cada estacao no instante t (indice da jusante)
        culpa = {}
        if z_regional:
            for cod in envolvidas:
                z = z_regional.get(cod)
                if z is None:
                    culpa = {}
                    break
                z = z.reindex(idx) if cod == jus else z.shift(lag).reindex(idx)
                culpa[cod] = (-z if cod == jus else z).clip(lower=0).fillna(0)
        if culpa:
            maxima = pd.concat(culpa.values(), axis=1).max(axis=1)
            sem_info = maxima < 1.0      # ninguem claramente descolado: divide igualmente
        for cod in envolvidas:
            pv = r["p_violacao"].copy()
            if culpa:
                fator = (culpa[cod] / maxima.where(maxima > 0, 1)).where(~sem_info, 1.0)
                pv = pv * fator
            if cod != jus:  # a violacao no instante t envolve a montante em t - defasagem
                pv = pv.shift(-lag)
            pv = pv.reindex(p_est[cod].index)
            p_est[cod] = pd.concat([p_est[cod], pv], axis=1).max(axis=1, skipna=True)
    return p_est, pares
