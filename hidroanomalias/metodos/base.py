"""
Contrato que todo metodo de deteccao segue. Para adicionar um metodo novo
(p.ex. GSIM, Leigh et al., Ye et al., Santos-Fernandez et al.):

  1. crie hidroanomalias/metodos/meu_metodo.py com uma classe que herda MetodoBase;
  2. declare os parametros (viram sliders/caixas no app automaticamente);
  3. implemente ajustar() e pontuar();
  4. registre a classe em hidroanomalias/metodos/__init__.py.

pontuar() devolve, por estacao, um DataFrame com as colunas:
  previsto, lo, hi        -> valor esperado e faixa de tolerancia (unidade da vazao)
  p_metodo                -> probabilidade de anomalia segundo o metodo (0..1)
  conjunto                -> 'treino' | 'validacao' | 'teste'
O pipeline junta isso com a consistencia montante-jusante e extrai os eventos.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import pandas as pd


@dataclass
class Parametro:
    id: str
    rotulo: str
    padrao: Any
    tipo: str = "float"               # float | int | escolha | bool
    minimo: Optional[float] = None
    maximo: Optional[float] = None
    passo: Optional[float] = None
    opcoes: Optional[List[Any]] = None
    ajuda: str = ""
    grupo: str = "modelo"             # modelo (exige retreino) | deteccao (so' re-pontua)
    calibravel: bool = True


@dataclass
class EstadoAjuste:
    """O que ajustar() devolve e pontuar() consome (modelos treinados, escalas...)."""
    metodo_id: str
    parametros: Dict[str, Any]
    modo: str
    codigos: List[str]
    conteudo: Dict[str, Any] = field(default_factory=dict)
    info: Dict[str, Any] = field(default_factory=dict)


class MetodoBase:
    id: str = "base"
    nome: str = "Metodo base"
    referencia: str = ""
    descricao: str = ""
    aviso: Optional[str] = None
    suporta_grupo: bool = False
    parametros: List[Parametro] = []

    def padroes(self) -> Dict[str, Any]:
        return {p.id: p.padrao for p in self.parametros}

    def completar(self, parametros: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        out = self.padroes()
        out.update({k: v for k, v in (parametros or {}).items() if v is not None and k in out})
        for p in self.parametros:
            if p.tipo == "int":
                out[p.id] = int(out[p.id])
            elif p.tipo == "float":
                out[p.id] = float(out[p.id])
            elif p.tipo == "bool":
                out[p.id] = bool(out[p.id])
        return out

    # ---- a implementar -------------------------------------------------------------
    def ajustar(self, dados, codigos: List[str], parametros: Dict[str, Any], modo: str = "individual",
                progresso: Optional[Callable[[float, str], None]] = None) -> EstadoAjuste:
        raise NotImplementedError

    def pontuar(self, estado: EstadoAjuste, dados, codigos: List[str],
                vazao: Optional[Dict[str, pd.Series]] = None,
                parametros: Optional[Dict[str, Any]] = None) -> Dict[str, pd.DataFrame]:
        """vazao (opcional) substitui as series observadas -- usado na calibracao
        com anomalias injetadas, sem precisar retreinar."""
        raise NotImplementedError

    def descrever(self) -> str:
        linhas = [self.nome, "=" * len(self.nome), self.descricao, "", f"Referencia: {self.referencia}", "",
                  "Parametros:"]
        for p in self.parametros:
            linhas.append(f"  - {p.id} ({p.rotulo}) = {p.padrao}  {p.ajuda}")
        return "\n".join(linhas)
