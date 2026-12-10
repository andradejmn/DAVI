import sys, time; sys.path.insert(0, ".")
from hidroanomalias.dados import carregar_config, carregar_dados
from hidroanomalias.pipeline import executar
from hidroanomalias.metricas import tabela_metricas
import pandas as pd
pd.set_option("display.width", 220)
cfg = carregar_config("config_roraima_horario.yaml", raiz="/home/claude/dados_usuario/ext/01_hidroclimatico",
                      pasta_resultados="resultados_roraima_h")
d = carregar_dados(cfg)
par = eval(sys.argv[1])
det = eval(sys.argv[2])
t0 = time.time()
ult = [0]
def prog(f, m):
    if time.time() - ult[0] > 30: ult[0] = time.time(); print(f"{time.time()-t0:5.0f}s {f:.2f} {m}", flush=True)
a = executar(d, "lstm", d.codigos, par, "individual", det, progresso=prog)
print(f"TEMPO {time.time()-t0:.0f}s", flush=True)
a.salvar("resultados_roraima_h/lstm_individual_h.pt")
print(tabela_metricas(a.resultados, "teste").to_string(index=False))
ev = a.tabela_eventos(); print(len(ev), "eventos"); print(ev.groupby(["estacao","tipo"]).size().unstack(fill_value=0))
