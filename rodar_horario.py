"""App HORARIO: python rodar_horario.py   ->  http://127.0.0.1:8051
(se nao houver analise horaria salva, treina a versao rapida para CPU, ~20-30 min;
 use --completo no Colab/GPU para os parametros completos)"""
import sys
sys.argv = [sys.argv[0], "--escala", "h"] + sys.argv[1:]
from iniciar import main
main()
