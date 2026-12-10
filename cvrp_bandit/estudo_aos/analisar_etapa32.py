#!/usr/bin/env python3
"""
analisar_etapa32.py
===================
Analise do Estudo 32 (replicas do ajustador da mistura estatica: 2 ajustes independentes, 33 avaliacoes cada, em P21 do CVRP e em P21 do CVRPTW) conforme o PRE-REGISTRO (diario, Entrada 161). dif = gap(a) - gap(b);
negativo = a melhor. Unidade = instancia (media das seeds viaveis); Wilcoxon bilateral pareado; IC95% bootstrap (10.000, semente 0); empate |dif| < 1e-9; MDE = 2,8 DP / raiz(n); equivalencia = IC90% em +-0,10 pp.
Bracos (rotulos '@P21'): U, RP e S33 do Estudo 21 (CVRP: 51 instancias) ou 28 (CVRPTW: 56 de Solomon), reutilizados; S33r1 e S33r2 = as misturas das replicas 1 e 2 do ajuste.
  CVRP    (Holm m=2): H214 RP - S33r1 ; H215 RP - S33r2                                  [significativamente NEGATIVOS: os pesos adaptativos vencem cada mistura reajustada]
  CVRPTW  (Holm m=2): H216 S33r1 - RP ; H217 S33r2 - RP                                  [significativamente NEGATIVOS: cada mistura reajustada vence os pesos adaptativos]
  Exploratorios       : S33rk - S33, S33rk - U, S33 - U, RP - U, RP - S33 em cada problema; a dispersao do gap medio das tres misturas (a original e as duas replicas) e o gap de ajuste de cada uma.
Uso: python estudo_aos/analisar_etapa32.py [--ensaio]   (--ensaio fabrica dados para exercitar o codigo; nada e gravado em results/)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analisar_etapa16 import contraste, pivo, com_holm  # noqa: E402
import analisar_etapa21 as a21  # noqa: E402
import analisar_etapa28 as a28  # noqa: E402

RES = a21.RES
COLS = a28.COLS


def ler_bloco(bloco):
    if bloco == "cvrp":
        base = a21.ler_novos("P21").assign(iteracoes=np.nan)[COLS]
        arq = RES / "etapa32_eval_cvrp.csv"
    else:
        base = a28.ler28()
        arq = RES / "etapa32_eval_tw.csv"
    base = base[base.braco.isin(["U@P21", "RP@P21", "S33@P21"])]
    novo = pd.read_csv(arq) if arq.exists() else pd.DataFrame(columns=COLS)
    if len(novo):
        novo["braco"] = novo.braco.str.replace(f"s32_{bloco}_r", "S33r", regex=False) + "@P21"
        novo = novo[COLS]
    return pd.concat([base, novo], ignore_index=True)


def fabricar(rng, bloco):
    inst = [(f"I{i:02d}", 100 + 4 * i) for i in range(51 if bloco == "cvrp" else 56)]
    efeito = ({"U@P21": 0.0, "RP@P21": -0.25, "S33@P21": 0.08, "S33r1@P21": 0.02, "S33r2@P21": 0.12} if bloco == "cvrp" else
              {"U@P21": 0.0, "RP@P21": -0.10, "S33@P21": -0.35, "S33r1@P21": -0.30, "S33r2@P21": -0.40})
    out = []
    for nome, n in inst:
        base = 1.0 + 0.004 * n + rng.normal(0, 0.4)
        for a, ef in efeito.items():
            for sd in range(1000, 1005):
                out.append(dict(braco=a, conjunto="X", instancia=nome, n_customers=n, seed=sd, viavel=True, gap_pct=base * (1 + 0.4 * ef) + rng.normal(0, 0.3), uso_d="|".join(["1"] * 12),
                                uso_r="|".join(["1"] * 9), iteracoes=1000))
    return pd.DataFrame(out)


def analisa_bloco(bloco, rng, ensaio):
    dados = fabricar(np.random.default_rng(7 if bloco == "cvrp" else 8), bloco) if ensaio else ler_bloco(bloco)
    t = pivo(dados).copy()
    print(f"\n=== {bloco.upper()}: {len(t)} instancias; gap medio (%) por braco ===\n{t.mean().round(3).sort_values().to_string()}")
    C = lambda cid, a, b, g: contraste(t, cid, a, b, rng, g)  # noqa: E731
    reps = [k for k in (1, 2) if f"S33r{k}@P21" in t.columns]
    if bloco == "cvrp":
        ids = {1: "H214", 2: "H215"}
        prim = [C(f"{ids[k]} RP-S33r{k}@P21", "RP@P21", f"S33r{k}@P21", "primario") for k in reps]
    else:
        ids = {1: "H216", 2: "H217"}
        prim = [C(f"{ids[k]} S33r{k}-RP@P21", f"S33r{k}@P21", "RP@P21", "primario") for k in reps]
    prim = com_holm(prim, 2) if prim else pd.DataFrame()
    expl = [C("S33-U@P21", "S33@P21", "U@P21", "explor"), C("RP-U@P21", "RP@P21", "U@P21", "explor"), C("RP-S33@P21", "RP@P21", "S33@P21", "explor")]
    for k in reps:
        expl += [C(f"S33r{k}-S33@P21", f"S33r{k}@P21", "S33@P21", "explor"), C(f"S33r{k}-U@P21", f"S33r{k}@P21", "U@P21", "explor")]
    ex = pd.DataFrame(expl)
    ex["p_holm"], ex["signif_005"] = ex.p_bruto, ex.p_bruto < 0.05
    r = pd.concat([prim, ex], ignore_index=True)
    print(r.drop(columns=["grupo", "a", "b"]).round(4).to_string(index=False))
    medias = {a.split("@")[0]: float(t[a].mean()) for a in t.columns if a.split("@")[0] in ("S33", "S33r1", "S33r2")}
    vals = np.array(list(medias.values()))
    disp = dict(bloco=bloco, n_misturas=len(vals), media=float(vals.mean()), dp=float(vals.std(ddof=1)) if len(vals) > 1 else float("nan"), amplitude=float(vals.max() - vals.min()),
                **{f"gap_{k}": v for k, v in medias.items()})
    print(f"dispersao do gap medio das misturas ajustadas ({bloco}): " + ", ".join(f"{k} {v:.3f}" for k, v in medias.items()) + f"; amplitude {disp['amplitude']:.3f} pp")
    return r, disp, {ids[k]: k for k in reps}


def main(ensaio=False):
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 250)
    res, disp, H = [], [], {}
    for bloco in ("cvrp", "tw"):
        r, d, ids = analisa_bloco(bloco, rng, ensaio)
        r.insert(0, "bloco", bloco)
        res.append(r)
        disp.append(d)
        for hid in ids:
            lin = r[r.id.str.startswith(hid + " ")].iloc[0]
            H[f"{hid} {'RP - S33r%d (CVRP)' % ids[hid] if bloco == 'cvrp' else 'S33r%d - RP (CVRPTW)' % ids[hid]} significativamente negativo (Holm m=2)"] = bool(lin.p_holm < 0.05 and lin.dif_pp < 0)
    print("\n=== hipoteses (pre-registro, Entrada 161) ===")
    for k, ok in H.items():
        print(f"  {'CONFIRMADA' if ok else 'REFUTADA  '}  {k}")
    print(f"  confirmadas: {sum(H.values())} de {len(H)} avaliadas (esperado no pre-registro: 3,10 de 4)")
    if not ensaio:
        esc = json.loads((RES / "etapa32_selecao.json").read_text()) if (RES / "etapa32_selecao.json").exists() else {}
        print("gap de ajuste do incumbente por replica: " + ", ".join(f"{k} {v['gap_ajuste']:.3f}" for k, v in esc.items()))
        pd.concat(res, ignore_index=True).to_csv(RES / "analise_etapa32.csv", index=False)
        pd.DataFrame(disp).to_csv(RES / "analise_etapa32_dispersao.csv", index=False)
        pd.DataFrame([dict(hipotese=k, confirmada=bool(ok)) for k, ok in H.items()]).to_csv(RES / "analise_etapa32_hipoteses.csv", index=False)


if __name__ == "__main__":
    main(ensaio="--ensaio" in sys.argv)
