"""App DIARIO: python rodar_diario.py   ->  http://127.0.0.1:8050
(treina em ~1-2 min se ainda nao houver analise diaria salva)"""
import sys
sys.argv = [sys.argv[0], "--escala", "D"] + sys.argv[1:]
from iniciar import main
main()
