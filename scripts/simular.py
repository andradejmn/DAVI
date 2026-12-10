"""
Roda a simulacao (treino + deteccao) de uma escala e grava os resultados que o site usa.

    python scripts/simular.py --escala D                      # diaria, LSTM, parametros do config
    python scripts/simular.py --escala h                      # horaria, versao rapida para CPU
    python scripts/simular.py --escala h --completo           # horaria com os parametros completos (GPU)
    python scripts/simular.py --escala D --metodo mediana_mad # outro metodo registrado
    python scripts/simular.py --escala D --parametros '{"epocas": 50}'

Grava em resultados_roraima/ (D) ou resultados_roraima_h/ (h):
    <metodo>_<modo>_<escala>.pt     analise completa (abre no app e no site)
    eventos_anomalos_<escala>.xlsx  relatorio de eventos (o mesmo do botao do app)
    simulacao_<escala>.csv          series com previsto, faixa e probabilidades

Os dados vem de dados/01_hidroclimatico (ou --raiz). Usado pelo GitHub Actions
(.github/workflows/simular.yml) e tambem pode ser rodado no seu computador.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

CONFIGS = {"D": "config_roraima.yaml", "h": "config_roraima_horario.yaml"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--escala", choices=["D", "h"], required=True)
    ap.add_argument("--metodo", default="lstm", help="id de um metodo registrado em hidroanomalias/metodos")
    ap.add_argument("--modo", choices=["individual", "grupo"], default="individual")
    ap.add_argument("--completo", action="store_true", help="horario: parametros completos do config (GPU)")
    ap.add_argument("--parametros", default="", help="JSON com parametros extras do metodo")
    ap.add_argument("--raiz", default=os.path.join(RAIZ, "dados", "01_hidroclimatico"))
    ap.add_argument("--sem-excel", action="store_true")
    a = ap.parse_args()

    import pandas as pd
    from hidroanomalias.dados import carregar_config, carregar_dados
    from hidroanomalias.metodos import REGISTRO
    from hidroanomalias.pipeline import executar
    from iniciar import ESCALAS  # mesma versao "rapida" do iniciar.py

    if a.metodo not in REGISTRO:
        sys.exit(f"Metodo '{a.metodo}' nao registrado. Disponiveis: {', '.join(REGISTRO)}")
    cfg = carregar_config(os.path.join(RAIZ, CONFIGS[a.escala]), raiz=a.raiz)
    print(f"=== Escala {a.escala} | metodo {a.metodo} ({a.modo}) | dados: {cfg['raiz']}", flush=True)
    dados = carregar_dados(cfg)

    parametros = {}
    if a.escala == "h" and a.metodo == "lstm" and not a.completo:
        parametros.update(ESCALAS["h"]["rapido"])
        print("Horario: versao rapida para CPU", parametros, flush=True)
    if a.parametros:
        parametros.update(json.loads(a.parametros))

    t0, ultimo = time.time(), [0.0]

    def progresso(frac, msg):
        if time.time() - ultimo[0] > 30 or frac >= 1:
            ultimo[0] = time.time()
            print(f"  [{100 * frac:3.0f}%] {time.time() - t0:6.0f}s  {msg}", flush=True)

    analise = executar(dados, a.metodo, dados.codigos, parametros, a.modo, progresso=progresso)
    pasta = cfg["pasta_resultados"]
    os.makedirs(pasta, exist_ok=True)

    arq_pt = os.path.join(pasta, f"{a.metodo}_{a.modo}_{a.escala}.pt")
    analise.salvar(arq_pt)
    print(f"Analise: {arq_pt} ({time.time() - t0:.0f} s)", flush=True)

    partes = [r.serie.assign(estacao=c) for c, r in analise.resultados.items()]
    df = pd.concat(partes).reset_index().rename(columns={"index": "tempo"})
    df = df.rename(columns={df.columns[0]: "tempo"})
    arq_csv = os.path.join(pasta, f"simulacao_{a.escala}.csv")
    df.to_csv(arq_csv, index=False)
    print(f"Simulacao: {arq_csv} ({len(df)} linhas)", flush=True)

    if not a.sem_excel:
        from hidroanomalias.relatorio import exportar_eventos_excel
        arq_xlsx = os.path.join(pasta, f"eventos_anomalos_{a.escala}.xlsx")
        exportar_eventos_excel(analise, dados, destino=arq_xlsx)
        print(f"Relatorio: {arq_xlsx}", flush=True)

    n_ev = sum(len(r.eventos) for r in analise.resultados.values())
    print(f"OK: {analise.rotulo} | {n_ev} regioes anomalas | {time.time() - t0:.0f} s", flush=True)
    resumo = os.environ.get("GITHUB_STEP_SUMMARY")
    if resumo:
        with open(resumo, "a", encoding="utf-8") as f:
            f.write(f"### Escala {a.escala}: {analise.rotulo}\n\n- regioes anomalas: {n_ev}\n"
                    f"- tempo: {time.time() - t0:.0f} s\n- parametros extras: `{parametros}`\n\n")


if __name__ == "__main__":
    main()
