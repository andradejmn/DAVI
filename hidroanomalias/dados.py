"""
Camada de dados: le a vazao telemetrica, as series hidroclimatologicas do GEE,
os metadados das estacoes e os poligonos das bacias, e devolve tudo alinhado
numa frequencia regular (diaria ou horaria).

Tudo o que depende do formato dos SEUS arquivos esta em config.yaml; este
modulo tenta detectar nomes de colunas, separador e formato de data quando
o config deixa o campo como null.
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

# ---------------------------------------------------------------------------
# nomes candidatos para deteccao automatica (comparacao em minusculas)
# ---------------------------------------------------------------------------
CANDIDATOS_TEMPO = ["datahora", "data_hora", "datetime", "data", "date", "time", "tempo",
                    "timestamp", "dt", "system:time_start", "time_start"]
CANDIDATOS_VAZAO = ["vazao", "vazao_m3s", "q", "q_m3s", "discharge", "streamflow", "flow",
                    "valor", "value", "medicao"]
CANDIDATOS_CHUVA = ["precipitation", "precipitacao", "precip", "chuva", "prcp", "pr", "chirps",
                    "total_precipitation", "total_precipitation_sum", "precipitationcal",
                    "precipitation_mm", "p", "rain", "rainfall", "imerg", "gpm"]
COLUNAS_GEE_IGNORAR = {"system:index", ".geo", "geo", "id", "codigo", "station", "estacao"}


# ---------------------------------------------------------------------------
# configuracao
# ---------------------------------------------------------------------------
def carregar_config(caminho: str = "config.yaml", **sobrescrever) -> dict:
    """Le o config.yaml. Chaves de 1o nivel podem ser sobrescritas por kwargs
    (p.ex. raiz='/content/drive/MyDrive/...')."""
    with open(caminho, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.update({k: v for k, v in sobrescrever.items() if v is not None})
    base = os.path.dirname(os.path.abspath(caminho))
    if not os.path.isabs(cfg["raiz"]):
        cfg["raiz"] = os.path.join(base, cfg["raiz"])
    if not os.path.isabs(cfg.get("pasta_resultados", "resultados")):
        cfg["pasta_resultados"] = os.path.join(base, cfg.get("pasta_resultados", "resultados"))
    return cfg


def _caminho(cfg: dict, rel: Optional[str]) -> Optional[str]:
    if rel is None:
        return None
    return rel if os.path.isabs(rel) else os.path.join(cfg["raiz"], rel)


# ---------------------------------------------------------------------------
# utilitarios de leitura
# ---------------------------------------------------------------------------
def _ler_csv(caminho: str, separador=None, decimal=".") -> pd.DataFrame:
    if separador is None:
        with open(caminho, "r", encoding="utf-8", errors="ignore") as f:
            cabecalho = f.readline()
        separador = ";" if cabecalho.count(";") > cabecalho.count(",") else ","
        if separador == ";" and decimal == ".":
            decimal = ","  # padrao brasileiro (Hidroweb/ANA)
    return pd.read_csv(caminho, sep=separador, decimal=decimal, low_memory=False)


def _achar_coluna(df: pd.DataFrame, candidatos: List[str], pedida: Optional[str], o_que: str) -> str:
    if pedida is not None:
        if pedida not in df.columns:
            raise KeyError(f"Coluna '{pedida}' ({o_que}) nao existe. Colunas: {list(df.columns)}")
        return pedida
    minusc = {c.lower().strip(): c for c in df.columns}
    for c in candidatos:
        if c in minusc:
            return minusc[c]
    for c in candidatos:  # correspondencia parcial (p.ex. 'precipitation_mean')
        for k, orig in minusc.items():
            if k.startswith(c) and len(c) > 2:
                return orig
    raise KeyError(f"Nao encontrei a coluna de {o_que}. Colunas: {list(df.columns)}. "
                   f"Informe o nome em config.yaml.")


def _converter_tempo(s: pd.Series) -> pd.DatetimeIndex:
    if pd.api.types.is_numeric_dtype(s):  # GEE: system:time_start em ms
        return pd.DatetimeIndex(pd.to_datetime(s, unit="ms"))
    s = s.astype(str)
    t = pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=False)
    if t.isna().mean() > 0.5:  # talvez dd/mm/aaaa
        t = pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=True)
    t = pd.DatetimeIndex(t)
    if t.tz is not None:  # remove fuso (mantem o horario registrado)
        t = t.tz_localize(None)
    return t


# ---------------------------------------------------------------------------
# leitores
# ---------------------------------------------------------------------------
def ler_estacoes(cfg: dict) -> pd.DataFrame:
    df = _ler_csv(_caminho(cfg, cfg["estacoes"]))
    df.columns = [c.lower().strip() for c in df.columns]
    if "codigo" not in df.columns:
        raise KeyError("estacoes.csv precisa da coluna 'codigo'.")
    df["codigo"] = df["codigo"].astype(str).str.strip()
    if "nome" not in df.columns:
        df["nome"] = df["codigo"]
    apelidos = {"lat": ["latitude", "lat_estacao", "lat_centroide", "y"],
                "lon": ["longitude", "lon_estacao", "lon_centroide", "long", "x"]}
    for c, alts in apelidos.items():
        if c not in df.columns:
            achou = next((a for a in alts if a in df.columns), None)
            if achou is None:
                raise KeyError(f"tabela de estacoes precisa da coluna '{c}' (ou {alts}).")
            df[c] = df[achou]
            df.attrs[f"{c}_origem"] = achou
    if "area_km2" not in df.columns:
        df["area_km2"] = np.nan
    if "codigo_jusante" not in df.columns:
        df["codigo_jusante"] = None
        if "ordem_montante_jusante" in df.columns:
            # rio unico: cada estacao drena para a proxima na ordem
            ordem = df.sort_values("ordem_montante_jusante")["codigo"].tolist()
            prox = dict(zip(ordem[:-1], ordem[1:]))
            df["codigo_jusante"] = df["codigo"].map(prox)
    df["codigo_jusante"] = df["codigo_jusante"].apply(
        lambda v: None if pd.isna(v) or str(v).strip() in ("", "nan", "None") else str(v).strip().split(".")[0])
    return df.set_index("codigo")


def ler_vazao(cfg: dict, codigo: str) -> pd.Series:
    c = cfg["vazao"]
    caminho = os.path.join(_caminho(cfg, c["pasta"]), c["padrao_arquivo"].format(codigo=codigo))
    if not os.path.exists(caminho):
        achados = glob.glob(os.path.join(_caminho(cfg, c["pasta"]), f"*{codigo}*"))
        if not achados:
            raise FileNotFoundError(caminho)
        caminho = achados[0]
    df = _ler_csv(caminho, c.get("separador"), c.get("decimal", "."))
    col_t = _achar_coluna(df, CANDIDATOS_TEMPO, c.get("coluna_tempo"), "tempo")
    col_q = _achar_coluna(df, CANDIDATOS_VAZAO, c.get("coluna_valor"), "vazao")
    s = pd.Series(pd.to_numeric(df[col_q], errors="coerce").values,
                  index=_converter_tempo(df[col_t]), name="vazao")
    s = s[~s.index.isna()].sort_index()
    s = s[~s.index.duplicated(keep="first")]
    s = s.resample(cfg["frequencia"]).agg(c.get("agregacao", "mean"))
    s.index.name = "tempo"
    return s


def _ler_gee_df(cfg: dict, codigo: str) -> pd.DataFrame:
    g = cfg["gee"]
    if g.get("arquivo_unico"):
        cache = cfg.setdefault("_cache_gee", {})
        if "df" not in cache:
            cache["df"] = _ler_csv(_caminho(cfg, g["arquivo_unico"]))
        df = cache["df"]
        col_id = g.get("coluna_id") or _achar_coluna(df, ["codigo", "station", "estacao", "id", "gauge_id"], None, "id")
        df = df[df[col_id].astype(str).str.split(".").str[0] == str(codigo)]
    else:
        pasta = _caminho(cfg, g["pasta"])
        caminho = os.path.join(pasta, g["padrao_arquivo"].format(codigo=codigo))
        if not os.path.exists(caminho):
            achados = glob.glob(os.path.join(pasta, f"*{codigo}*.csv"))
            if not achados:
                raise FileNotFoundError(caminho)
            caminho = achados[0]
        df = _ler_csv(caminho)
    return df


def ler_gee(cfg: dict, codigo: str) -> pd.DataFrame:
    g = cfg["gee"]
    df = _ler_gee_df(cfg, codigo)
    col_t = _achar_coluna(df, CANDIDATOS_TEMPO, g.get("coluna_tempo"), "tempo (GEE)")
    tempo = _converter_tempo(df[col_t])
    excluir = tuple(p.lower() for p in (g.get("excluir_prefixos") or ["vazao", "cota", "nivel"]))
    if g.get("variaveis"):
        cols = list(g["variaveis"])
    else:
        # ATENCAO: colunas derivadas da vazao (p.ex. vazao_mm) NAO podem entrar como
        # covariaveis -- seria vazamento do alvo para a rede.
        cols = [c for c in df.columns if c != col_t and c.lower() not in COLUNAS_GEE_IGNORAR
                and not c.lower().startswith(excluir) and c.lower() not in {x.lower() for x in CANDIDATOS_TEMPO}
                and pd.api.types.is_numeric_dtype(df[c])]
    out = df[cols].apply(pd.to_numeric, errors="coerce")
    out.index = tempo
    out = out[~out.index.isna()].sort_index()
    out = out[~out.index.duplicated(keep="first")]
    chuva = detectar_variavel_chuva(out.columns, g.get("variavel_chuva"))
    agg = {c: ("sum" if c == chuva else "mean") for c in out.columns}
    agg.update(g.get("agregacao") or {})
    freq = cfg["frequencia"]
    # se o GEE for mais grosso que a frequencia (p.ex. diario -> horario), repete o valor
    passo = pd.Series(out.index).diff().median()
    passo_alvo = passo_frequencia(freq)
    if pd.notna(passo) and passo > passo_alvo:
        out = out.resample(freq).ffill()
        if chuva is not None:  # distribui a chuva igualmente entre os passos finos
            out[chuva] = out[chuva] / max(int(round(passo / passo_alvo)), 1)
        return out
    return out.resample(freq).agg(agg)


def passo_frequencia(freq: str) -> pd.Timedelta:
    """'D' -> 1 dia, 'h' -> 1 hora, '15min' -> 15 min (compativel com pandas 2 e 3)."""
    t0 = pd.Timestamp("2000-01-01")
    return (t0 + pd.tseries.frequencies.to_offset(freq)) - t0


def passos_por_dia(freq: str) -> float:
    return pd.Timedelta(days=1) / passo_frequencia(freq)


def detectar_variavel_chuva(colunas, pedida=None) -> Optional[str]:
    if pedida:
        return pedida
    minusc = {c.lower(): c for c in colunas}
    for c in CANDIDATOS_CHUVA:
        if c in minusc:
            return minusc[c]
    for c in CANDIDATOS_CHUVA:
        if len(c) > 2:
            for k, orig in minusc.items():
                if c in k:
                    return orig
    return None


def ler_bacias(cfg: dict) -> Optional[dict]:
    """Devolve um GeoJSON (dict) com properties.codigo = codigo da estacao."""
    caminho = _caminho(cfg, cfg.get("bacias"))
    if caminho is None or not os.path.exists(caminho):
        return None
    col = cfg.get("bacias_coluna_codigo", "codigo")
    if caminho.lower().endswith((".geojson", ".json")):
        with open(caminho, "r", encoding="utf-8") as f:
            gj = json.load(f)
    else:
        import geopandas as gpd  # disponivel no Colab
        gdf = gpd.read_file(caminho).to_crs(4326)
        gdf["geometry"] = gdf.geometry.simplify(0.002)
        gj = json.loads(gdf.to_json())
    for ft in gj["features"]:
        v = ft["properties"].get(col)
        ft["properties"]["codigo"] = None if v is None else str(v).split(".")[0]
        ft["id"] = ft["properties"]["codigo"]
        ft["geometry"] = _simplificar_geometria(ft["geometry"])
    # bacias aninhadas: desenha as maiores primeiro para as menores ficarem visiveis por cima
    gj["features"].sort(key=lambda f: -_n_area(f))
    return gj


def _n_area(ft) -> float:
    a = ft["properties"].get("area_km2")
    try:
        return float(a)
    except (TypeError, ValueError):
        return 0.0


def _simplificar_geometria(geom: dict, max_vertices: int = 1500) -> dict:
    """Reduz o numero de vertices (so' para desenhar; nao altera calculos)."""
    def anel(r):
        if len(r) <= max_vertices:
            return r
        k = int(np.ceil(len(r) / max_vertices))
        out = r[::k]
        if out[-1] != r[-1]:
            out.append(r[-1])
        return out
    if geom["type"] == "Polygon":
        return {"type": "Polygon", "coordinates": [anel(r) for r in geom["coordinates"]]}
    if geom["type"] == "MultiPolygon":
        return {"type": "MultiPolygon", "coordinates": [[anel(r) for r in p] for p in geom["coordinates"]]}
    return geom


def completar_estacoes_com_bacias(estacoes: pd.DataFrame, bacias: Optional[dict]) -> pd.DataFrame:
    """Usa os atributos do arquivo de bacias (nome, lat_est/lon_est, area_km2) para
    completar a tabela de estacoes -- p.ex. quando ela so' tem centroides."""
    if bacias is None:
        return estacoes
    e = estacoes.copy()
    usou_centroide = "centroide" in str(e.attrs.get("lat_origem", ""))
    for ft in bacias["features"]:
        p, cod = ft["properties"], ft["properties"].get("codigo")
        if cod not in e.index:
            continue
        nome = p.get("nome") or p.get("name")
        if nome and str(e.loc[cod, "nome"]) == str(cod):
            e.loc[cod, "nome"] = str(nome).title()
        lat = p.get("lat_est", p.get("lat_estacao", p.get("latitude")))
        lon = p.get("lon_est", p.get("lon_estacao", p.get("longitude")))
        if lat is not None and lon is not None and (usou_centroide or pd.isna(e.loc[cod, "lat"])):
            e.loc[cod, "lat"], e.loc[cod, "lon"] = float(lat), float(lon)
        if pd.isna(e.loc[cod, "area_km2"]) and p.get("area_km2") is not None:
            e.loc[cod, "area_km2"] = float(p["area_km2"])
    return e


def ler_indicadores(cfg: dict, codigo: str) -> Optional[pd.DataFrame]:
    """Colunas de qualidade que vem junto com a vazao (p.ex. codigos da ANA).
    Nao sao rotulos de anomalia, mas servem de comparacao."""
    cols = cfg["vazao"].get("indicadores") or []
    if not cols:
        return None
    c = cfg["vazao"]
    caminho = os.path.join(_caminho(cfg, c["pasta"]), c["padrao_arquivo"].format(codigo=codigo))
    df = _ler_csv(caminho, c.get("separador"), c.get("decimal", "."))
    col_t = _achar_coluna(df, CANDIDATOS_TEMPO, c.get("coluna_tempo"), "tempo")
    cols = [x for x in cols if x in df.columns]
    if not cols:
        return None
    out = df[cols].apply(pd.to_numeric, errors="coerce")
    out.index = _converter_tempo(df[col_t])
    out = out[~out.index.isna()].sort_index()
    out = out[~out.index.duplicated(keep="first")]
    agg = {x: ("min" if ("status" in x.lower() or "n_reg" in x.lower()) else "max") for x in out.columns}
    out = out.resample(cfg["frequencia"]).agg(agg)
    out.index.name = "tempo"
    return out


def ler_gabarito(cfg: dict, codigo: str) -> Optional[pd.Series]:
    """Rotulos de anomalia (opcional). So' existe nos dados sinteticos de exemplo,
    onde as anomalias foram injetadas -- serve para verificar o metodo."""
    pasta = _caminho(cfg, cfg.get("gabarito"))
    if pasta is None:
        return None
    caminho = os.path.join(pasta, f"{codigo}_gabarito.csv")
    if not os.path.exists(caminho):
        return None
    df = pd.read_csv(caminho, parse_dates=["tempo"])
    return df.set_index("tempo")["anomalia"].astype(bool)


# ---------------------------------------------------------------------------
# objeto que agrupa tudo
# ---------------------------------------------------------------------------
@dataclass
class ConjuntoDados:
    cfg: dict
    estacoes: pd.DataFrame
    vazao: Dict[str, pd.Series]
    clima: Dict[str, pd.DataFrame]
    bacias: Optional[dict] = None
    gabarito: Dict[str, pd.Series] = field(default_factory=dict)
    variavel_chuva: Optional[str] = None
    indicadores: Dict[str, pd.DataFrame] = field(default_factory=dict)

    @property
    def codigos(self) -> List[str]:
        return list(self.vazao.keys())

    @property
    def freq(self) -> str:
        return self.cfg["frequencia"]

    def nome(self, codigo: str) -> str:
        n = self.estacoes.loc[codigo, "nome"] if codigo in self.estacoes.index else codigo
        return f"{codigo} - {n}" if str(n) != str(codigo) else str(codigo)

    def tabela(self, codigo: str) -> pd.DataFrame:
        """vazao + variaveis do GEE alinhadas no mesmo indice regular."""
        q = self.vazao[codigo]
        cl = self.clima.get(codigo)
        df = q.to_frame("vazao")
        if cl is not None:
            df = df.join(cl, how="left")
        return df

    def variaveis_clima(self) -> List[str]:
        """variaveis presentes em TODAS as estacoes (necessario no modo grupo)."""
        conj = None
        for c in self.clima.values():
            conj = set(c.columns) if conj is None else conj & set(c.columns)
        return sorted(conj or [])

    def montantes(self, codigo: str) -> List[str]:
        """estacoes imediatamente a montante (as que apontam para 'codigo')."""
        e = self.estacoes
        return [c for c in e.index[e["codigo_jusante"] == codigo] if c in self.vazao]

    def jusante(self, codigo: str) -> Optional[str]:
        if codigo not in self.estacoes.index:
            return None
        j = self.estacoes.loc[codigo, "codigo_jusante"]
        return j if j in self.vazao else None


def carregar_dados(cfg: dict, codigos: Optional[List[str]] = None, verbose: bool = True) -> ConjuntoDados:
    estacoes = ler_estacoes(cfg)
    codigos = codigos or list(estacoes.index)
    vazao, clima, gabarito, indicadores = {}, {}, {}, {}
    for cod in codigos:
        try:
            vazao[cod] = ler_vazao(cfg, cod)
        except FileNotFoundError:
            if verbose:
                print(f"[aviso] sem arquivo de vazao para {cod} -- estacao ignorada")
            continue
        try:
            cl = ler_gee(cfg, cod)
            clima[cod] = cl.reindex(vazao[cod].index)
        except FileNotFoundError:
            if verbose:
                print(f"[aviso] sem series do GEE para {cod}")
        ind = ler_indicadores(cfg, cod)
        if ind is not None:
            indicadores[cod] = ind.reindex(vazao[cod].index)
        gb = ler_gabarito(cfg, cod)
        if gb is not None:
            gabarito[cod] = gb.reindex(vazao[cod].index, fill_value=False)
    variavel_chuva = None
    if clima:
        variavel_chuva = detectar_variavel_chuva(next(iter(clima.values())).columns,
                                                 cfg["gee"].get("variavel_chuva"))
    if verbose:
        print(f"{len(vazao)} estacoes carregadas | frequencia={cfg['frequencia']} | "
              f"variaveis GEE={sorted(set().union(*[set(c.columns) for c in clima.values()])) if clima else []} | "
              f"chuva='{variavel_chuva}'")
    bacias = ler_bacias(cfg)
    estacoes = completar_estacoes_com_bacias(estacoes, bacias)
    return ConjuntoDados(cfg=cfg, estacoes=estacoes, vazao=vazao, clima=clima,
                         bacias=bacias, gabarito=gabarito, variavel_chuva=variavel_chuva,
                         indicadores=indicadores)
