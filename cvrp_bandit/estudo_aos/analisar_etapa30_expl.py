#!/usr/bin/env python3
"""
analisar_etapa30_expl.py
========================
Analise EXPLORATORIA POS-HOC do Estudo 30 (diario, Entrada 162; NAO pre-registrada, so rotulada): a moderacao pelo numero de rotas K (e por n) dos ganhos de cada braco sobre a uniforme, para saber
se a moderacao por K do ganho total do RP (Estudo 26: Spearman -0,35) vem da escala de q ou do que o RP acrescenta a ela (H209: Spearman de RP - Uq com K = +0,02). Roda DEPOIS da analise unica
(`analisar_etapa30.py`) e nao altera nenhuma conclusao confirmatoria. dif = gap(a) - gap(b); negativo = a melhor. Unidade = instancia; Spearman bilateral; parcial = correlacao de postos dos residuos de postos.
Uso: python estudo_aos/analisar_etapa30_expl.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analisar_etapa16 import pivo  # noqa: E402
import analisar_etapa26 as a26  # noqa: E402
import analisar_etapa30 as a30  # noqa: E402


def parcial(x, y, z):
    """Spearman parcial de x e y dado z: correlacao de Pearson dos residuos de postos."""
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    r, p = stats.pearsonr(ex, ey)
    return float(r), float(p)


def main():
    dados = a30.ler30({"c_estrela": 1.0})
    t = pivo(dados).copy()
    K = a26.ler_k().reindex(t.index)
    n = dados.drop_duplicates("instancia").set_index("instancia").n_customers.reindex(t.index)
    print(f"=== exploratorio pos-hoc (Estudo 30): {len(t)} instancias; moderacao por K e por n dos ganhos (Spearman) ===")
    linhas = []
    for a, b in (("RP", "U"), ("Uq", "U"), ("SRPq", "U"), ("RP", "Uq"), ("SRPq", "Uq"), ("RP", "SRPq")):
        d = (t[a] - t[b]).values
        rk, pk = stats.spearmanr(K.values, d)
        rn, pn = stats.spearmanr(n.values, d)
        rpk, ppk = parcial(K.values, d, n.values)
        rpn, ppn = parcial(n.values, d, K.values)
        linhas.append(dict(contraste=f"{a} - {b}", dif_media=float(d.mean()), rho_K=float(rk), p_K=float(pk), rho_n=float(rn), p_n=float(pn), rho_K_dado_n=rpk, p_K_dado_n=ppk, rho_n_dado_K=rpn, p_n_dado_K=ppn))
    r = pd.DataFrame(linhas)
    print(r.round(4).to_string(index=False))
    print(f"correlacao de postos entre K e n nas {len(t)} instancias: {stats.spearmanr(K.values, n.values)[0]:.3f}")
    r.to_csv(a30.RES / "analise_etapa30_expl.csv", index=False)


if __name__ == "__main__":
    main()
