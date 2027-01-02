#!/usr/bin/env python3
"""
analisar_revisao_externa.py
===========================
Contas EXPLORATORIAS post hoc pedidas pelo parecer externo (diario, Entradas 189 e 190). So dados existentes; nenhuma execucao nova; nenhuma decisao confirmatoria.
  (1) RP - SRPi (pesos adaptativos menos a mistura estatica copiada da outra seed), 98 instancias do Estudo 26: diferenca, IC95%, IC90% e equivalencia em 0,10 e 0,15 pp.
  (2) Auditoria de equivalencia nos Estudos 10 e 11 (politicas adaptativas contra a uniforme): quantas equivalentes em 0,10 pp e o menor limite inferior do IC90%.
  (3) Reducao relativa do gap no Estudo 27: mediana da razao por instancia (a mesma estatistica dos Estudos 21, 25 e 26) e razao das medias.
  (4) Tempo de parede RP / uniforme, mediana por instancia, com orcamento igual (Estudos 21 P21, 26 e 28 P21).
Unidade = instancia (media das seeds); bootstrap de instancias (10.000, semente 0). Saida: results/aos_study/analise_revisao_externa.json
Uso: python estudo_aos/analisar_revisao_externa.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analisar_etapa27 as a27  # noqa: E402
import analisar_etapa33 as a33  # noqa: E402
from analisar_etapa16 import pivo  # noqa: E402

RES = a33.RES
rng = np.random.default_rng(0)


def resumo(dif):
    dif = np.asarray(dif, float)
    b = dif[rng.integers(0, len(dif), (10_000, len(dif)))].mean(axis=1)
    lo, lo90, hi90, hi = np.percentile(b, [2.5, 5, 95, 97.5])
    return dict(n=len(dif), dif=dif.mean(), lo=lo, hi=hi, lo90=lo90, hi90=hi90, p=float(stats.wilcoxon(dif).pvalue),
                eq010=bool(lo90 > -0.10 and hi90 < 0.10), eq015=bool(lo90 > -0.15 and hi90 < 0.15), mde=2.8 * dif.std(ddof=1) / len(dif) ** 0.5)


def main():
    out = {}
    t = pivo(a33.ler33()[0])
    out["RP_SRPi"] = resumo(t["RP"] - t["SRPi"])

    pol = ("ucb1c", "pmc", "hgucbc", "ts", "exp3", "eff")
    cen = [("S10", "s10_", pd.read_csv(RES / "etapa10_eval.csv")), ("S11_L", "s11_", pd.read_csv(RES / "etapa11_evalL.csv"))]
    e = pd.read_csv(RES / "etapa11_eval74.csv")
    cen += [("S11_E1", "s11_", e[e.nivel == 1]), ("S11_E2", "s11_", e[e.nivel == 5])]
    aud = []
    for nome, pref, d in cen:
        p = pivo(d)
        p.columns = [c.replace(pref, "") for c in p.columns]
        aud += [dict(cenario=nome, politica=a, **resumo(p[a] - p["U"])) for a in pol if a in p]
    out["auditoria"] = aud

    d = a27.ler27()
    p = pivo(d)
    r = p.index.map(lambda i: a27.chave(i)[1])
    out["reducao27"] = {str(k): dict(mediana=float(((g["RP"] - g["U"]) / g["U"]).median()), razao_medias=float((g["RP"] - g["U"]).mean() / g["U"].mean())) for k, g in p.groupby(r)}

    tempo = {}
    for nome, arq, a, b in (("S21", "etapa21_eval_P21.csv", "s21_P21_RP", "s21_P21_U"), ("S26", "etapa26_eval.csv", "s26_RP", "s26_U"), ("S28", "etapa28_eval.csv", "s28_RP", "s28_U")):
        q = pd.read_csv(RES / arq).groupby(["braco", "instancia"]).tempo_s.mean().unstack(0)
        tempo[nome] = float((q[a] / q[b]).median())
    out["tempo_RP_U"] = tempo
    (RES / "analise_revisao_externa.json").write_bytes((json.dumps(out, indent=1, default=float) + "\n").encode())
    print(json.dumps({k: v for k, v in out.items() if k != "auditoria"}, indent=1, default=float))
    a = pd.DataFrame(aud)
    print(a.drop(columns=["n", "p"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
