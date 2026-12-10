#!/bin/bash
# Fila do Estudo 32 (replicas do ajustador da mistura estatica; diario, Entrada 161). ESPERA o fim de fila_30.sh e fila_31.sh; depois roda a regressao exata (uma vez), os ajustes das replicas 1 e 2 em P21 do CVRP
# e a avaliacao, e os das replicas 1 e 2 em P21 do CVRPTW e a avaliacao; RETOMAVEL (o ES retoma pelo arquivo de estado; cada modo pula o que ja esta no CSV). NUNCA dois runners no mesmo CSV.
cd "$(dirname "$0")/.." || exit 1
sleep 180
while pgrep -f "fila_30\.sh|fila_31\.sh" > /dev/null; do sleep 60; done
source direcao1_local/venv/bin/activate
set -e
R=results/aos_study
echo "[$(date +%H:%M:%S)] FILA 32 INICIADA"
if ! grep -q "REGRESSAO EXATA: OK" "$R/etapa32_regressao_log.txt" 2>/dev/null; then
  python3 -u estudo_aos/run_aos_etapa32.py --regressao >> "$R/etapa32_regressao_log.txt" 2>&1
fi
for b in cvrp tw; do
  for k in 1 2; do
    echo "[$(date +%H:%M:%S)] ajuste $b replica $k"
    python3 -u estudo_aos/run_aos_etapa32.py --ajuste $b --rep $k --workers 11 >> "$R/etapa32_ajuste_${b}_r${k}_log.txt" 2>&1
  done
  python3 -u estudo_aos/run_aos_etapa32.py --selecionar >> "$R/etapa32_selecionar_log.txt" 2>&1
  echo "[$(date +%H:%M:%S)] avaliacao $b"
  python3 -u estudo_aos/run_aos_etapa32.py --eval $b --workers 11 >> "$R/etapa32_eval_${b}_log.txt" 2>&1
done
echo "FILA 32 CONCLUIDA"
