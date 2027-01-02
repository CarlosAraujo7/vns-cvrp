#!/usr/bin/env python3
"""
analisar_etapa37.py
===================
Analise do Estudo 37 (os pesos adaptativos contra configuracoes ajustadas pelo irace) conforme o PRE-REGISTRO (diario, Entrada 191). dif = gap(a) - gap(b); negativo = a melhor.
Unidade = instancia (160 novas). O valor de uma familia ajustada (Uq, S, RPt) numa instancia e a media dos TRES ajustes independentes (cada um com a media das suas 2 seeds); RP: media de 6 seeds; U: de 3.
Wilcoxon bilateral pareado; IC bootstrap (10.000, semente 0); MDE = 2,8 DP / raiz(n); equivalencia = IC90% dentro de +-0,10 pp.
  Primarios (Holm m=2)   : H238 RP - S  ; H239 RP - Uq   ("significativamente NEGATIVAS")
  Equivalencia           : H240 RP e S equivalentes em +-0,10 pp (IC90%)
  Secundarios (Holm m=2) : H241 S - U ; H242 RPt - RP    ("significativamente NEGATIVAS")
  Exploratorios          : demais pares; cada ajuste k em separado; classes de tamanho; Spearman com o numero de rotas; variacao entre ajustes; configuracoes finais; tempo.
Uso: python estudo_aos/analisar_etapa37.py [--ensaio]   (--ensaio fabrica dados; nada e gravado)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analisar_etapa16 import contraste, com_holm  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "aos_study"
FAM, NK = ("Uq", "S", "RPt"), (1, 2, 3)
SEEDS = {"U": [1000, 1001, 1002], "RP": list(range(1000, 1006)), **{f"{f}{k}": [1000 + 2 * (k - 1), 1001 + 2 * (k - 1)] for f in FAM for k in NK}}
N_INST = 160


def fabricar(rng):
    ef = {"U": 0.0, "RP": -0.20, "Uq": -0.10, "S": -0.15, "RPt": -0.21}
    out = []
    for i in range(N_INST):
        n = (100, 200, 300, 400)[i % 4]
        base, desvio = 2 + rng.normal(0, 0.5), {a: rng.normal(0, 0.15) for a in ef}
        for b, seeds in SEEDS.items():
            a = b.rstrip("123")
            for s in seeds:
                out.append(dict(braco=b, instancia=f"X-syne{i + 1:02d}-n{n + 1}", n_customers=n, seed=s, viavel=True, gap_pct=base + ef[a] + desvio[a] + rng.normal(0, 0.6), tempo_s=1.0, iteracoes=1000))
    return pd.DataFrame(out), pd.Series({d["instancia"]: float(15 + i % 50) for i, d in enumerate({o["instancia"]: o for o in out}.values())})


def ler():
    d = pd.read_csv(RES / "etapa37_eval.csv")
    d["braco"] = d.braco.str.replace("s37_", "", regex=False)
    m = pd.read_csv(ROOT / "instances" / "SYN37_EVAL" / "metadata.csv")
    return d, pd.Series(dict(zip(m.nome, m.rotas_ref)), dtype=float)


def conferir(d):
    """O desenho completo esta nos dados: 160 instancias, cada braco com as suas seeds, sem duplicatas."""
    assert not d.duplicated(["braco", "instancia", "seed"]).any()
    assert d.instancia.nunique() == N_INST and set(d.braco) == set(SEEDS)
    for b, s in SEEDS.items():
        x = d[d.braco == b]
        assert len(x) == N_INST * len(s) and sorted(x.seed.unique()) == s, b
    print(f"desenho completo: {len(d)} execucoes; inviaveis: {int((~d.viavel).sum())}")


def main(ensaio=False):
    pd.set_option("display.width", 250)
    rng = np.random.default_rng(0)
    d, K = fabricar(np.random.default_rng(37)) if ensaio else ler()
    conferir(d)
    b = d[d.viavel].groupby(["instancia", "braco"]).gap_pct.mean().unstack()
    assert b.notna().all().all(), "instancia sem execucao viavel em algum braco"
    t = b.copy()
    for f in FAM:
        t[f] = b[[f"{f}{k}" for k in NK]].mean(axis=1)
    n_cl, K = d.groupby("instancia").n_customers.first().reindex(t.index), K.reindex(t.index)
    print("\n=== gap medio (%) ===\n" + t.mean().round(3).sort_values().to_string())
    C = lambda cid, a, bb, g, sub=None: contraste(t if sub is None else t[sub.values], cid, a, bb, rng, g)  # noqa: E731
    prim = com_holm([C("H238 RP-S", "RP", "S", "primario"), C("H239 RP-Uq", "RP", "Uq", "primario")], 2)
    sec = com_holm([C("H241 S-U", "S", "U", "secundario"), C("H242 RPt-RP", "RPt", "RP", "secundario")], 2)
    ex = [C(f"{a}-{c}", a, c, "explor") for a, c in (("RP", "U"), ("Uq", "U"), ("RPt", "U"), ("S", "Uq"), ("RPt", "S"), ("RPt", "Uq"))]
    ex += [C(f"RP-{f}{k}", "RP", f"{f}{k}", "explor_ajuste") for f in FAM for k in NK]
    ex += [C(f"RP-{f}@n={n}", "RP", f, "explor_classe", n_cl == n) for f in ("S", "Uq", "U") for n in sorted(n_cl.unique())]
    ex = pd.DataFrame(ex)
    ex["p_holm"], ex["signif_005"] = ex.p_bruto, ex.p_bruto < 0.05
    r = pd.concat([prim, sec, ex], ignore_index=True)
    print("\n=== contrastes (os exploratorios sem correcao) ===\n" + r.drop(columns=["a", "b"]).round(4).to_string(index=False))
    g = lambda cid: r[r.id.str.startswith(cid + " ")].iloc[0]  # noqa: E731
    neg = lambda x: bool(x.p_holm < 0.05 and x.dif_pp < 0)  # noqa: E731
    H = {"H238 RP - S significativamente negativo (primario, Holm m=2)": neg(g("H238")), "H239 RP - Uq significativamente negativo (primario, Holm m=2)": neg(g("H239")),
         "H240 RP e S equivalentes em +-0,10 pp (IC90%)": bool(g("H238").equiv_010), "H241 S - U significativamente negativo (secundario, Holm m=2)": neg(g("H241")),
         "H242 RPt - RP significativamente negativo (secundario, Holm m=2)": neg(g("H242"))}
    print("\n=== hipoteses (pre-registro, Entrada 191) ===")
    for k, ok in H.items():
        print(f"  {'CONFIRMADA' if ok else 'REFUTADA  '}  {k}")
    print(f"  confirmadas: {sum(H.values())} de 5 (esperado no pre-registro: 2,30)")
    linhas = []
    for f in FAM:
        m = [b[f"{f}{k}"].mean() for k in NK]
        linhas.append(dict(familia=f, **{f"gap_{k}": x for k, x in zip(NK, m)}, dp_entre_ajustes=float(np.std(m, ddof=1))))
    aj = pd.DataFrame(linhas)
    print("\n=== exploratorio: gap medio por ajuste (os tres ajustes usam seeds diferentes) ===\n" + aj.round(4).to_string(index=False))
    cor = pd.DataFrame([dict(contraste=f"RP-{f}", **dict(zip(("rho", "p"), map(float, stats.spearmanr(K, t["RP"] - t[f]))))) for f in ("U", "Uq", "S")])
    print("\n=== exploratorio: Spearman com o numero de rotas da referencia ===\n" + cor.round(4).to_string(index=False))
    print("\n=== exploratorio: tempo medio (s) e iteracoes ===\n" + d.groupby("braco")[["tempo_s", "iteracoes"]].mean().round(1).to_string())
    if not ensaio:
        for f in FAM:
            for k in NK:
                print(f"final {f}{k}: {(RES / 'irace37' / f'final_{f}_{k}.txt').read_text().strip()}")
        r.to_csv(RES / "analise_etapa37.csv", index=False)
        aj.to_csv(RES / "analise_etapa37_ajustes.csv", index=False)
        cor.to_csv(RES / "analise_etapa37_rotas.csv", index=False)
        pd.DataFrame([dict(hipotese=k, confirmada=ok) for k, ok in H.items()]).to_csv(RES / "analise_etapa37_hipoteses.csv", index=False)


if __name__ == "__main__":
    main(ensaio="--ensaio" in sys.argv)
