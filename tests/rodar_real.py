import sys, time; sys.path.insert(0, ".")
import pandas as pd
from hidroanomalias.dados import carregar_config, carregar_dados
from hidroanomalias.pipeline import executar
from hidroanomalias.metricas import tabela_metricas
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
freq, modo = sys.argv[1], sys.argv[2]
par = eval(sys.argv[3]) if len(sys.argv) > 3 else {}
d = carregar_dados(carregar_config("config_roraima.yaml", frequencia=freq), verbose=False)
t0 = time.time()
a = executar(d, "lstm", parametros=par, modo=modo, progresso=lambda f, m: print(f"{f:.2f} {m}", flush=True) if "epoca" not in m or m.split("epoca ")[1].split(",")[0].endswith("01") else None)
print(f"TEMPO {time.time()-t0:.0f}s")
nome = f"resultados_roraima/lstm_{modo}_{freq}.pt"; a.salvar(nome); print("salvo", nome)
for cj in ["validacao", "teste"]:
    print(cj); print(tabela_metricas(a.resultados, cj).to_string(index=False))
ev = a.tabela_eventos(); print(len(ev), "eventos"); print(ev.groupby(["estacao", "tipo"]).size().unstack(fill_value=0))
print(ev.head(15).to_string())
