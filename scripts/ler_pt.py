"""
Le uma analise salva (.pt, formato portavel do hidroanomalias) SEM PyTorch.

O .pt e' um zip com um pickle (data.pkl) e os bytes de cada tensor (data/<n>).
Aqui os tensores viram arrays do numpy; as redes neurais nao sao reconstruidas
(o site so' precisa de resultados, consistencia montante-jusante e info do treino).
"""
from __future__ import annotations

import os
import pickle
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_DTYPES = {"DoubleStorage": np.float64, "FloatStorage": np.float32, "HalfStorage": np.float16,
           "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16,
           "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_}
_TORCH_DT = {"float64": np.float64, "float32": np.float32, "float16": np.float16, "int64": np.int64,
             "int32": np.int32, "int16": np.int16, "int8": np.int8, "uint8": np.uint8, "bool": np.bool_}


class _Tipo:
    def __init__(self, nome):
        self.nome = nome


def _rebuild(storage, offset, size, stride, *_):
    buf, dt = storage
    a = np.frombuffer(buf, dtype=dt)
    if not size:
        return a[offset:offset + 1].reshape(()).copy()
    item = a.itemsize
    return np.lib.stride_tricks.as_strided(a[offset:], shape=tuple(size),
                                           strides=tuple(s * item for s in stride)).copy()


def _carregar_pickle(caminho):
    z = zipfile.ZipFile(caminho)
    nomes = z.namelist()
    pkl = next(n for n in nomes if n.endswith("data.pkl"))
    raiz = pkl[: -len("data.pkl")]

    class U(pickle.Unpickler):
        def find_class(self, mod, nome):
            if mod == "torch._utils" and nome.startswith("_rebuild_tensor"):
                return _rebuild
            if mod == "torch._utils" and nome == "_rebuild_parameter":
                return lambda t, *a: t
            if mod.startswith("torch"):
                return _Tipo(nome)
            return super().find_class(mod, nome)

        def persistent_load(self, pid):
            _, tipo, chave, _loc, _n = pid[:5]
            nome = tipo.nome if isinstance(tipo, _Tipo) else str(tipo)
            dt = _DTYPES.get(nome)
            if dt is None:  # UntypedStorage + dtype (versoes novas): pid[1] pode ser o dtype
                dt = _TORCH_DT.get(nome, np.uint8)
            return (z.read(f"{raiz}data/{chave}"), dt)

    return U(z.open(pkl)).load()


def carregar(caminho):
    """dict com: metodo_id, modo, codigos, parametros, parametros_deteccao, criado_em,
    resultados {cod: {serie, eventos}}, consistencia {cod_jus: DataFrame}, info (do treino)."""
    from hidroanomalias.portavel import de_portavel
    obj = _carregar_pickle(caminho)
    if not (isinstance(obj, dict) and obj.get("__formato__") == "hidroanomalias-portavel"):
        raise ValueError(f"{caminho}: formato nao reconhecido")
    out = {k: obj.get(k) for k in ["metodo_id", "modo", "codigos", "parametros", "parametros_deteccao", "criado_em"]}
    out["parametros"] = de_portavel(out["parametros"])
    out["parametros_deteccao"] = de_portavel(out["parametros_deteccao"])
    out["resultados"] = de_portavel(obj["resultados"])
    out["consistencia"] = de_portavel(obj.get("consistencia") or {})
    try:
        out["info"] = de_portavel(obj["estado"]["info"])
    except Exception as ex:  # info pode conter objetos que exigem PyTorch
        print("[aviso] info do treino nao lida:", ex)
        out["info"] = {}
    return out


if __name__ == "__main__":
    a = carregar(sys.argv[1])
    print(a["metodo_id"], a["modo"], a["codigos"], a["criado_em"])
    print("deteccao:", a["parametros_deteccao"])
    for c, d in a["consistencia"].items():
        print("consistencia", c, None if d is None else (d.shape, list(d.columns), d.attrs))
    print("info:", {k: (list(v.keys()) if isinstance(v, dict) else type(v).__name__) for k, v in a["info"].items()})
