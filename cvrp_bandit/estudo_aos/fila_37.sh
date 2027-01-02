#!/bin/bash
# Fila do Estudo 37 (diario, Entrada 191). RETOMAVEL em qualquer ponto. NUNCA duas filas ao mesmo tempo. 1 processo, prioridade minima (pedido do pesquisador, 25/12/2026).
cd "$(dirname "$0")/.." || exit 1
exec 9> /tmp/fila37.lock; flock -n 9 || { echo "fila 37 ja esta rodando"; exit 1; }
source direcao1_local/venv/bin/activate
set -eE; trap 'echo "[$(date "+%d/%m %H:%M")] FILA 37 PAROU COM ERRO"' ERR
R=results/aos_study; A=$R/irace37; mkdir -p "$A"
export HGS_THREADS=1 OMP_NUM_THREADS=1
echo "[$(date '+%d/%m %H:%M')] FILA 37 INICIADA"
nice -n 19 python3 -u estudo_aos/gerar_instancias_sinteticas.py SYN37_TUNE SYN37_EVAL
nice -n 19 python3 -u estudo_aos/gerar_solucoes_iniciais.py | grep -v "ja existe" || true
nice -n 19 python3 -u estudo_aos/run_aos_etapa37.py --instancias
grep -q "REGRESSAO EXATA: OK" "$R/etapa37_regressao_log.txt" 2>/dev/null || nice -n 19 python3 -u estudo_aos/run_aos_etapa37.py --regressao > "$R/etapa37_regressao_log.txt" 2>&1
for k in 1 2 3; do for f in Uq RPt S; do
  [ -s "$A/final_${f}_$k.txt" ] && continue
  echo "[$(date '+%d/%m %H:%M')] ajuste $f $k"
  nice -n 19 Rscript estudo_aos/irace_etapa37.R $f $k "$A" SYN37_TUNE > "$A/log_${f}_$k.txt" 2>&1
  [ -s "$A/final_${f}_$k.txt" ]
done; done
echo "[$(date '+%d/%m %H:%M')] avaliacao"
nice -n 19 python3 -u estudo_aos/run_aos_etapa37.py --eval --workers 1 >> "$R/etapa37_eval_log.txt" 2>&1
echo "[$(date '+%d/%m %H:%M')] FILA 37 CONCLUIDA"
