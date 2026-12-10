"""
Treina (se precisar) e abre o app de uma escala de tempo.

    python iniciar.py --escala D               # diario  -> http://127.0.0.1:8050
    python iniciar.py --escala h               # horario -> http://127.0.0.1:8051
    python iniciar.py --escala h --treinar     # forca um novo treino
    python iniciar.py --escala h --completo    # treino horario completo (GPU); padrao na CPU e' o rapido

A pasta dos dados (01_hidroclimatico) vem de --raiz ou do arquivo caminhos.txt
(uma linha com o caminho), para nao precisar digitar toda vez.
"""
import argparse
import glob
import os
import sys
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)

ESCALAS = {
    "D": {"config": "config_roraima.yaml", "porta": 8050, "nome": "DIARIA",
          "rapido": {}},  # diario ja' e' rapido: parametros do artigo
    "h": {"config": "config_roraima_horario.yaml", "porta": 8051, "nome": "HORARIA",
          # versao leve para CPU (~20-30 min nas 4 estacoes). O config tem o completo (GPU).
          "rapido": {"ativacao": "tanh", "janela_dias": 2, "lote": 1024, "epocas": 45, "paciencia": 6,
                     "amostras_mc": 5, "taxa_aprendizado": 0.002}},
}


def ler_raiz(arg):
    if arg:
        return arg
    arq = os.path.join(AQUI, "caminhos.txt")
    if os.path.exists(arq):
        with open(arq, encoding="utf-8") as f:
            linha = f.readline().strip().strip('"')
        if linha:
            return linha
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--escala", choices=["D", "h"], default="D")
    ap.add_argument("--raiz", default=None, help="pasta 01_hidroclimatico (ou escreva-a em caminhos.txt)")
    ap.add_argument("--treinar", action="store_true", help="treina de novo mesmo havendo analise salva")
    ap.add_argument("--completo", action="store_true", help="horario: usa os parametros completos do config (GPU)")
    ap.add_argument("--so-treinar", action="store_true", help="treina e sai, sem abrir o app")
    ap.add_argument("--porta", type=int, default=None)
    a = ap.parse_args()

    from hidroanomalias.dados import carregar_config, carregar_dados
    from hidroanomalias.pipeline import executar

    esc = ESCALAS[a.escala]
    raiz = ler_raiz(a.raiz)
    cfg = carregar_config(os.path.join(AQUI, esc["config"]), raiz=raiz)
    if not os.path.isdir(cfg["raiz"]):
        sys.exit(f"Pasta de dados nao encontrada: {cfg['raiz']}\n"
                 f"Use --raiz \"C:/.../01_hidroclimatico\" ou escreva o caminho em {os.path.join(AQUI, 'caminhos.txt')}")
    print(f"=== Escala {esc['nome']} | dados: {cfg['raiz']} | resultados: {cfg['pasta_resultados']}")
    dados = carregar_dados(cfg)

    salvas = glob.glob(os.path.join(cfg["pasta_resultados"], "*.pt"))
    if a.treinar or not salvas:
        parametros = {} if (a.escala == "D" or a.completo) else esc["rapido"]
        print(f"Treinando o LSTM ({'parametros do config' if not parametros else 'versao rapida para CPU'})...")
        t0 = time.time()
        ultimo = [0.0]

        def progresso(frac, msg):
            if time.time() - ultimo[0] > 20 or frac >= 1:
                ultimo[0] = time.time()
                print(f"  [{100 * frac:3.0f}%] {time.time() - t0:5.0f}s  {msg}", flush=True)

        analise = executar(dados, "lstm", dados.codigos, parametros, "individual", progresso=progresso)
        os.makedirs(cfg["pasta_resultados"], exist_ok=True)
        nome = os.path.join(cfg["pasta_resultados"], f"lstm_individual_{a.escala}.pt")
        analise.salvar(nome)
        print(f"Analise salva em {nome} ({time.time() - t0:.0f} s)")
    else:
        print(f"Usando a analise salva mais recente em {cfg['pasta_resultados']} (use --treinar para treinar de novo)")

    if a.so_treinar:
        return
    from hidroanomalias.app import criar_app
    app = criar_app(dados=dados)
    porta = a.porta or esc["porta"]
    print(f"\n>>> App {esc['nome']} em http://127.0.0.1:{porta}   (Ctrl+C para fechar)\n")
    app.run(host="127.0.0.1", port=porta, debug=False)


if __name__ == "__main__":
    main()
