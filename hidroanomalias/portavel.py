"""
Formato portavel das analises salvas (.pt).

Um arquivo salvo com pickle de objetos do pandas/numpy so' abre com versoes
compativeis dessas bibliotecas (p.ex. salvo no pandas 3 nao abre no pandas 2).
Aqui tudo vira numeros, textos, listas, dicionarios e tensores do PyTorch;
as tabelas (DataFrame/Series) e as redes sao reconstruidas ao abrir.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

T = "__tipo__"


def _torch():
    import torch
    return torch


# ---------------------------------------------------------------------------
# colunas e indices
# ---------------------------------------------------------------------------
def _coluna(v: pd.Series):
    torch = _torch()
    if pd.api.types.is_bool_dtype(v.dtype):
        return {T: "bool", "t": torch.tensor(v.to_numpy(dtype=bool).tolist(), dtype=torch.bool)}
    if pd.api.types.is_datetime64_any_dtype(v.dtype):
        d = pd.to_datetime(v)
        try:
            d = d.dt.as_unit("ns")      # pandas 3 pode guardar em us/ms/s
        except (AttributeError, TypeError):
            pass
        ns = d.astype("int64").tolist()  # NaT -> int64 minimo
        return {T: "datahora", "ns": torch.tensor(ns, dtype=torch.int64)}
    if pd.api.types.is_numeric_dtype(v.dtype):
        return {T: "num", "t": torch.tensor(v.to_numpy(dtype="float64").tolist(), dtype=torch.float64),
                "inteiro": bool(pd.api.types.is_integer_dtype(v.dtype))}
    # texto ou misto: lista python (NaN -> None)
    return {T: "lista", "v": [None if (x is None or (isinstance(x, float) and np.isnan(x))) else _escalar(x)
                              for x in v.tolist()]}


def _de_coluna(c, n):
    if c[T] == "bool":
        return np.array(c["t"].tolist(), dtype=bool)
    if c[T] == "datahora":
        return pd.to_datetime(pd.Series(c["ns"].tolist(), dtype="int64"), unit="ns").to_numpy()
    if c[T] == "num":
        arr = np.array(c["t"].tolist(), dtype="float64")
        if c.get("inteiro") and not np.isnan(arr).any():
            return arr.astype("int64")
        return arr
    return np.array(c["v"], dtype=object)


def _indice(idx: pd.Index):
    torch = _torch()
    if isinstance(idx, pd.DatetimeIndex):
        try:
            idx = idx.as_unit("ns")     # pandas 3 pode guardar em us/ms/s
        except (AttributeError, TypeError):
            pass
        return {T: "idx_datahora", "ns": torch.tensor(idx.asi8.tolist(), dtype=torch.int64), "nome": idx.name}
    if isinstance(idx, pd.RangeIndex):
        return {T: "idx_range", "inicio": int(idx.start), "fim": int(idx.stop), "passo": int(idx.step), "nome": idx.name}
    return {T: "idx_lista", "v": [_escalar(x) for x in idx.tolist()], "nome": idx.name}


def _de_indice(d):
    if d[T] == "idx_datahora":
        return pd.DatetimeIndex(pd.to_datetime(d["ns"].tolist(), unit="ns"), name=d["nome"])
    if d[T] == "idx_range":
        return pd.RangeIndex(d["inicio"], d["fim"], d["passo"], name=d["nome"])
    return pd.Index(d["v"], name=d["nome"])


def _escalar(x):
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, pd.Timestamp):
        return {T: "ts", "v": x.isoformat()}
    if isinstance(x, pd.Timedelta):
        return {T: "td", "ns": int(x.value)}
    return x


# ---------------------------------------------------------------------------
# conversao recursiva
# ---------------------------------------------------------------------------
def para_portavel(obj, parametros_modelo=None, _redes=None):
    torch = _torch()
    _redes = {} if _redes is None else _redes
    rec = lambda o: para_portavel(o, parametros_modelo, _redes)  # noqa: E731
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (np.generic, pd.Timestamp, pd.Timedelta)):
        if isinstance(obj, (pd.Timestamp, pd.Timedelta)) and pd.isna(obj):
            return None
        return _escalar(obj)
    if isinstance(obj, dict):
        return {str(k) if not isinstance(k, str) else k: rec(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return {T: "tupla", "v": [rec(v) for v in obj]}
    if isinstance(obj, list):
        return [rec(v) for v in obj]
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in "biuf":
            return {T: "array", "t": torch.tensor(obj.astype("float64" if obj.dtype.kind == "f" else obj.dtype).tolist()),
                    "dtype": str(obj.dtype)}
        return {T: "array_obj", "v": [rec(v) for v in obj.tolist()]}
    if isinstance(obj, pd.DataFrame):
        return {T: "df", "colunas": [str(c) for c in obj.columns],
                "dados": {str(c): _coluna(obj[c]) for c in obj.columns},
                "indice": _indice(obj.index), "attrs": rec(dict(obj.attrs))}
    if isinstance(obj, pd.Series):
        return {T: "serie", "nome": obj.name if isinstance(obj.name, (str, type(None))) else str(obj.name),
                "dados": _coluna(obj), "indice": _indice(obj.index)}
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, torch.nn.Module):
        chave = id(obj)
        if chave in _redes:
            return {T: "rede_ref", "id": chave}
        _redes[chave] = True
        p = parametros_modelo or {}
        primeira = obj.recorrentes[0]
        n_entrada = primeira.nativa.input_size if hasattr(primeira, "nativa") else primeira.W.in_features
        return {T: "rede", "id": chave, "n_entrada": int(n_entrada),
                "args": {k: p.get(k) for k in ("celula", "ativacao", "unidades", "n_camadas", "dropout",
                                               "unidades_densa")},
                "estado": {k: v.detach().cpu() for k, v in obj.state_dict().items()}}
    if type(obj).__name__ == "_Escala":
        return {T: "escala", "min": rec(obj.min), "amp": rec(obj.amp)}
    raise TypeError(f"tipo nao suportado no formato portavel: {type(obj)}")


def de_portavel(obj, _redes=None):
    _redes = {} if _redes is None else _redes
    rec = lambda o: de_portavel(o, _redes)  # noqa: E731
    if isinstance(obj, list):
        return [rec(v) for v in obj]
    if not isinstance(obj, dict):
        return obj
    tipo = obj.get(T)
    if tipo is None:
        return {k: rec(v) for k, v in obj.items()}
    if tipo == "ts":
        return pd.Timestamp(obj["v"])
    if tipo == "td":
        return pd.Timedelta(obj["ns"], unit="ns")
    if tipo == "tupla":
        return tuple(rec(v) for v in obj["v"])
    if tipo == "array":
        return np.array(obj["t"].tolist(), dtype=obj["dtype"])
    if tipo == "array_obj":
        return np.array([rec(v) for v in obj["v"]], dtype=object)
    if tipo == "df":
        idx = _de_indice(obj["indice"])
        df = pd.DataFrame({c: _de_coluna(obj["dados"][c], len(idx)) for c in obj["colunas"]}, index=idx)
        df.attrs.update(rec(obj["attrs"]))
        return df
    if tipo == "serie":
        idx = _de_indice(obj["indice"])
        return pd.Series(_de_coluna(obj["dados"], len(idx)), index=idx, name=obj["nome"])
    if tipo == "escala":
        from .metodos.lstm_park2022 import _Escala
        e = _Escala.__new__(_Escala)
        e.min, e.amp = rec(obj["min"]), rec(obj["amp"])
        return e
    if tipo == "rede":
        from .metodos.lstm_park2022 import RedePark2022
        a = obj["args"]
        rede = RedePark2022(obj["n_entrada"], a["celula"], a["ativacao"], a["unidades"], a["n_camadas"],
                            a["dropout"], a["unidades_densa"])
        rede.load_state_dict(obj["estado"])
        rede.eval()
        _redes[obj["id"]] = rede
        return rede
    if tipo == "rede_ref":
        return _redes[obj["id"]]
    if tipo in ("bool", "datahora", "num", "lista"):
        return _de_coluna(obj, None)
    if tipo.startswith("idx_"):
        return _de_indice(obj)
    raise ValueError(f"tipo desconhecido no arquivo: {tipo}")
