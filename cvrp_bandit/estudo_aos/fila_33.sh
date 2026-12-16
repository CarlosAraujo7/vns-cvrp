#!/bin/bash
# Fila do Estudo 33 (escada de contrafactuais dos pesos adaptativos e o metodo 'sonda e compromisso'; diario, Entrada 167). Roda a regressao exata (uma vez), as 196 execucoes do RP com o uso por quarto
# (cada uma conferida contra a do Estudo 26: se alguma difere, a fila PARA), o ajuste de f do PTC, a selecao e a avaliacao (SRPi, SRPit, PTC); RETOMAVEL (cada modo pula o que ja esta no CSV).
# NUNCA dois runners no mesmo CSV.
cd "$(dirname "$0")/.." || exit 1
while pgrep -f "fila_3[0-2]\.sh" > /dev/null; do sleep 60; done
source direcao1_local/venv/bin/activate
set -e
R=results/aos_study
echo "[$(date +%H:%M:%S)] FILA 33 INICIADA"
if ! grep -q "REGRESSAO EXATA: OK" "$R/etapa33_regressao_log.txt" 2>/dev/null; then
  python3 -u estudo_aos/run_aos_etapa33.py --regressao --workers 11 >> "$R/etapa33_regressao_log.txt" 2>&1
fi
echo "[$(date +%H:%M:%S)] RP com o uso por quarto"
python3 -u estudo_aos/run_aos_etapa33.py --rp-fases --workers 11 >> "$R/etapa33_rp_fases_log.txt" 2>&1
grep -q "IDENTICAS as do Estudo 26" "$R/etapa33_rp_fases_log.txt"
echo "[$(date +%H:%M:%S)] ajuste de f do PTC"
python3 -u estudo_aos/run_aos_etapa33.py --calibrar --workers 11 >> "$R/etapa33_calibrar_log.txt" 2>&1
python3 -u estudo_aos/run_aos_etapa33.py --selecionar >> "$R/etapa33_selecionar_log.txt" 2>&1
echo "[$(date +%H:%M:%S)] avaliacao"
python3 -u estudo_aos/run_aos_etapa33.py --eval --workers 11 >> "$R/etapa33_eval_log.txt" 2>&1
echo "FILA 33 CONCLUIDA"
