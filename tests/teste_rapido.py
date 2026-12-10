import sys, time
sys.path.insert(0, ".")
from hidroanomalias.dados import carregar_config, carregar_dados
from hidroanomalias.pipeline import executar
from hidroanomalias.metricas import tabela_metricas
import pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
dados = carregar_dados(carregar_config("config.yaml"), verbose=False)
cfgs = eval(sys.argv[1]) if len(sys.argv) > 1 else [{}]
modo = sys.argv[2] if len(sys.argv) > 2 else "individual"
for c in cfgs:
    t0 = time.time()
    a = executar(dados, c.pop("metodo", "lstm"), parametros=c, modo=modo)
    print(c, modo, f"{time.time()-t0:.0f}s")
    print(tabela_metricas(a.resultados, "teste").to_string(index=False))
