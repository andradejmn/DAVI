"""Exercita o layout e os callbacks principais do app via cliente HTTP de teste."""
import json, sys
sys.path.insert(0, ".")
from hidroanomalias.app import criar_app

CFG = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
app = criar_app(CFG, **({"raiz": sys.argv[3]} if len(sys.argv) > 3 else {}))
cli = app.server.test_client()
assert cli.get("/").status_code == 200
lay = cli.get("/_dash-layout"); assert lay.status_code == 200
deps = cli.get("/_dash-dependencies").json
print(len(deps), "callbacks")

def chamar(output, inputs, state=None):
    dep = [d for d in deps if d["output"] == output]
    assert dep, output
    d = dep[0]
    corpo = {"output": output, "outputs": None, "inputs": inputs, "state": state or [], "changedPropIds": [f"{inputs[0]['id']}.{inputs[0]['property']}"]}
    # outputs no formato esperado
    outs = []
    for o in d["output"].strip(".").split("...") if d["output"].startswith("..") else [d["output"]]:
        idd, prop = o.rsplit(".", 1)
        outs.append({"id": idd, "property": prop})
    corpo["outputs"] = outs if len(outs) > 1 else outs[0]
    r = cli.post("/_dash-update-component", json=corpo)
    if r.status_code != 200:
        print("FALHOU", output, r.status_code, r.data[:2000].decode()); return None
    return r.json["response"] if r.data else None

foco = sys.argv[2] if len(sys.argv) > 2 else "99000030"
TODAS = list(app._estado["analise"].codigos) if app._estado["analise"] else []
r = chamar("..fig-mapa.figure...tab-resumo.children..", [{"id":"versao","property":"data","value":0},{"id":"foco","property":"value","value":foco},{"id":"mapa-metrica","property":"value","value":"pct"},{"id":"mapa-fundo","property":"value","value":"satelite"},{"id":"mapa-enquadre","property":"value","value":"brasil"}])
print("mapa ok", len(r["fig-mapa"]["figure"]["data"]))
r = chamar("fig-serie.figure", [{"id":"versao","property":"data","value":0},{"id":"foco","property":"value","value":foco},{"id":"zoom","property":"data","value":None},{"id":"ver-gabarito","property":"value","value":["s"]}])
print("serie ok", len(r["fig-serie"]["figure"]["data"]))
r = chamar("..fig-calor.figure...tab-eventos.children..", [{"id":"versao","property":"data","value":0},{"id":"estacoes","property":"value","value":TODAS}])
print("regioes ok")
r = chamar("..fig-mensal.figure...fig-clim.figure..", [{"id":"versao","property":"data","value":0},{"id":"foco","property":"value","value":foco},{"id":"estacoes","property":"value","value":TODAS}])
print("mensal ok")
r = chamar("..fig-mj.figure...fig-mj-disp.figure..", [{"id":"versao","property":"data","value":0},{"id":"mj-jus","property":"value","value":foco}], [[{"id":{"type":"det","id":"tolerancia_espacial"},"property":"id","value":{"type":"det","id":"tolerancia_espacial"}}],[{"id":{"type":"det","id":"tolerancia_espacial"},"property":"value","value":0.1}]])
print("mj ok" if r else "mj ?")
r = chamar("..tab-metricas.children...fig-perda.figure...fig-obsprev.figure..", [{"id":"versao","property":"data","value":0},{"id":"foco","property":"value","value":foco}])
print("desempenho ok")
r = chamar("info-metodo.children", [{"id":"versao","property":"data","value":0},{"id":"metodo","property":"value","value":"lstm"}])
print(r["info-metodo"]["children"][-900:])
r = chamar("..painel-modelo.children...painel-det-metodo.children...aviso-metodo.children...modo.options..", [{"id":"metodo","property":"value","value":"mediana_mad"}])
print("painel ok")

r = chamar("ficha.children", [{"id":"foco","property":"value","value":foco},{"id":"versao","property":"data","value":0}])
print("ficha ok", str(r)[:300])

r = chamar("fig-todas.figure", [{"id":"versao","property":"data","value":0},{"id":"estacoes","property":"value","value":TODAS},{"id":"todas-camadas","property":"value","value":["anomalias","chuva","evapo","previsto","indicador"]},{"id":"todas-evapo","property":"value","value":None},{"id":"zoom","property":"data","value":None},{"id":"todas-layout","property":"value","value":"juntas"},{"id":"todas-unidade","property":"value","value":"especifica"}])
print("todas ok", len(r["fig-todas"]["figure"]["data"]))
