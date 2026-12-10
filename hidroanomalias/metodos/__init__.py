"""
Registro de metodos. O app e o pipeline listam o que estiver aqui.

Para plugar um metodo novo:
    from .meu_metodo import MeuMetodo
    REGISTRO["meu_id"] = MeuMetodo()

Espacos reservados (portar do app em R): GSIM, Leigh et al., Ye et al.,
Santos-Fernandez et al.
"""
from .base import EstadoAjuste, MetodoBase, Parametro
from .lstm_park2022 import MetodoLSTMPark2022
from .mediana_mad import MetodoMedianaMAD

REGISTRO = {
    "lstm": MetodoLSTMPark2022(),
    "mediana_mad": MetodoMedianaMAD(),
    # "gsim": MetodoGSIM(),
    # "leigh": MetodoLeigh(),
    # "ye": MetodoYe(),
    # "santos": MetodoSantosFernandez(),
}

__all__ = ["REGISTRO", "MetodoBase", "Parametro", "EstadoAjuste"]
