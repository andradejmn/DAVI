"""Inicia o app localmente:  python app.py [--config config.yaml] [--raiz PASTA] [--porta 8050]"""
import argparse

from hidroanomalias.app import criar_app

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--raiz", default=None, help="sobrescreve 'raiz' do config (pasta dos dados)")
    ap.add_argument("--porta", type=int, default=8050)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    app = criar_app(a.config, raiz=a.raiz)
    app.run(host=a.host, port=a.porta, debug=False)
