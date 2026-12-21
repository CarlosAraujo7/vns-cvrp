#!/bin/bash
# Fila do Estudo 34 (razao de equivalencia em orcamento, BER; diario, Entrada 170). Roda a regressao exata (uma vez) e a avaliacao (U nos niveis 0,5, 1,5, 2 e 3; RP nos niveis 0,5 e 2; 1.176 execucoes);
# RETOMAVEL (pula o que ja esta no CSV). NUNCA dois runners no mesmo CSV.
cd "$(dirname "$0")/.." || exit 1
while pgrep -f "fila_3[0-3]\.sh" > /dev/null; do sleep 60; done
source direcao1_local/venv/bin/activate
set -e
R=results/aos_study
W=${W:-2}   # no maximo 2 processos, prioridade baixa (pedido do pesquisador, 21/12/2026: nao travar o computador); o numero de processos nao muda nenhum resultado (sementes por execucao)
echo "[$(date +%H:%M:%S)] FILA 34 INICIADA"
if ! grep -q "REGRESSAO EXATA: OK" "$R/etapa34_regressao_log.txt" 2>/dev/null; then
  nice -n 19 python3 -u estudo_aos/run_aos_etapa34.py --regressao --workers "$W" >> "$R/etapa34_regressao_log.txt" 2>&1
fi
grep -q "REGRESSAO EXATA: OK" "$R/etapa34_regressao_log.txt"
echo "[$(date +%H:%M:%S)] avaliacao"
nice -n 19 python3 -u estudo_aos/run_aos_etapa34.py --eval --workers "$W" >> "$R/etapa34_eval_log.txt" 2>&1
echo "FILA 34 CONCLUIDA"
