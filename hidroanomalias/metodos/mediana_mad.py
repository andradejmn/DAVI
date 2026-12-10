"""
Metodo de referencia simples: mediana movel + MAD sobre log(vazao).
Nao treina nada -- serve como base de comparacao para o LSTM e como exemplo
minimo de como plugar um metodo novo no registro.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..probabilidade import prob_de_z, z_de_prob
from .base import EstadoAjuste, MetodoBase, Parametro


class MetodoMedianaMAD(MetodoBase):
    id = "mediana_mad"
    nome = "Mediana movel + MAD"
    referencia = "Leys et al. (2013) J. Exp. Soc. Psychol. 49:764 (MAD como escala robusta)"
    descricao = ("Compara cada valor de log(1+Q) com a mediana de uma janela centrada; a escala e' o MAD da "
                 "mesma janela. Rapido, sem treino e sem usar as series do GEE.")
    suporta_grupo = False
    parametros = [
        Parametro("janela_dias", "Janela (dias)", 15, "int", 3, 120, 1),
        Parametro("mad_minimo", "MAD minimo (log)", 0.05, "float", 0.0, 0.5, 0.01,
                  ajuda="evita escala zero em recessoes muito suaves"),
        Parametro("fracao_treino", "Fracao 'treino' (so' p/ separar o periodo de teste)", 0.75, "float",
                  0.5, 0.9, 0.05, calibravel=False),
    ]

    def ajustar(self, dados, codigos, parametros, modo="individual", progresso=None):
        p = self.completar(parametros)
        cortes = {}
        for cod in codigos:
            idx = dados.vazao[cod].dropna().index
            cortes[cod] = idx[int(len(idx) * p["fracao_treino"]) - 1]
        if progresso:
            progresso(1.0, "pronto")
        return EstadoAjuste(self.id, p, modo, list(codigos), conteudo={"cortes": cortes})

    def pontuar(self, estado, dados, codigos, vazao=None, parametros=None, nivel=0.99):
        from ..dados import passos_por_dia
        p = dict(estado.parametros)
        p.update({k: v for k, v in (parametros or {}).items() if k in p})
        vazao = vazao or dados.vazao
        w = max(3, int(round(p["janela_dias"] * passos_por_dia(dados.freq))))
        zn = z_de_prob(nivel)
        out = {}
        for cod in codigos:
            y = np.log1p(vazao[cod].clip(lower=0))
            med = y.rolling(w, center=True, min_periods=max(3, w // 3)).median()
            mad = (y - med).abs().rolling(w, center=True, min_periods=max(3, w // 3)).median() * 1.4826
            mad = mad.clip(lower=p["mad_minimo"])
            z = (y - med) / mad
            corte = estado.conteudo["cortes"][cod]
            out[cod] = pd.DataFrame({
                "previsto": np.expm1(med), "lo": np.expm1(med - zn * mad).clip(lower=0),
                "hi": np.expm1(med + zn * mad), "z": z, "p_metodo": prob_de_z(z),
                "conjunto": np.where(y.index <= corte, "treino", "teste")}, index=y.index)
        return out
