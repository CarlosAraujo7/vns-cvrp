#!/usr/bin/env python3
"""
analisar_etapa35.py
===================
Analise do Estudo 35 (extensao da curva da uniforme; 98 instancias novas do Estudo 26, P21 do CVRP) conforme o PRE-REGISTRO (diario, Entrada 176).
Mesmas definicoes do Estudo 34 (analisar_etapa34.py: PAV nao crescente com pesos iguais, interpolacao LINEAR em ln(nivel), b* no menor nivel de um trecho plano, BER_A(b0) = b* / b0, bootstrap de instancias
10.000 com semente 0 e a curva recalculada em cada reamostra), com a curva da uniforme em SETE niveis: 0,5; 1; 1,5; 2; 3 (Estudos 26 e 34) e 4; 6 (este estudo). Censura: y acima do gap em 0,5 -> b* = 0,5;
y abaixo do gap em 6 -> b* = 6.
  H230 (equivalencia)    : R = BER_RP(2) / BER_RP(0,5) com IC90% bootstrap dentro de [0,87; 1,15] (multiplicador de orcamento constante)
  Familia (Holm m=3)     : H231 R < 1 (p bootstrap bilateral de ln R); H232 RP@2 - U@4 > 0 (Wilcoxon: no dobro do orcamento os pesos valem menos que o dobro); H233 U@6 - U@3 < 0 (Wilcoxon)
  Avaliabilidade         : se a estimativa pontual de BER_RP(0,5) ou de BER_RP(2) estiver censurada, ou mais de 5% das reamostras de uma delas, H230 e H231 sao 'nao avaliaveis' (contam como nao confirmadas).
  Exploratorios          : a curva da uniforme com IC; a BER do RP em 0,5, 1 e 2 e o atlas do nivel 1 na curva de sete niveis, tambem por conjunto; RP@2 - U@6; os retornos por duplicacao
                           (U@2 - U@1, U@4 - U@2 e a curvatura U@1 - 2 U@2 + U@4); as cordas de dois pontos (nivel 1 e nivel r, r em {0,5; 1,5; 2; 3; 4; 6}); a BER por instancia do RP em 1 e 2 (curva
                           isotonica propria de sete niveis) e o Spearman com K; as iteracoes da uniforme em b* contra as do RP em 1 e 2.
Uso: python estudo_aos/analisar_etapa35.py [--ensaio]   (--ensaio fabrica dados para exercitar o codigo; nada e gravado em results/)
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analisar_etapa16 import contraste, pivo, com_holm  # noqa: E402
import analisar_etapa26 as a26  # noqa: E402
import analisar_etapa34 as a34  # noqa: E402

RES = a34.RES
COLS = a34.COLS
NIV7 = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
ARMS1 = a34.ARMS1
PROB = {"H230": 0.03, "H231": 0.45, "H232": 0.50, "H233": 0.90}
NBOOT = a34.NBOOT
EQ_LO, EQ_HI = a34.EQ_LO, a34.EQ_HI
rot, pav_dec, b_estrela, avaliavel = a34.rot, a34.pav_dec, a34.b_estrela, a34.avaliavel


def ler35():
    d = a34.ler34()
    e = pd.read_csv(RES / "etapa35_eval.csv")
    e["braco"] = [rot(b.replace("s35_", ""), float(nv)) for b, nv in zip(e.braco, e.nivel)]
    return pd.concat([d[COLS], e[COLS]], ignore_index=True)


def fabricar(rng):
    """ENSAIO: a curva conhecida do ensaio do Estudo 34 (g_U(b) = base (1 - 0,30 ln b + 0,06 ln^2 b), decrescente ate b = 12); o RP vale a uniforme com 1,35 b (BER verdadeira constante: R = 1)."""
    inst = [("X_FRESH", f"X-n{200 + 5 * i}-k{10 + i}", 199 + 5 * i, 10 + 2 * i) for i in range(38)] + [("SYN_REP", f"X-synr{k + 1:02d}-n{n + 1}", n, int(n / (4 + k))) for n in (100, 200, 300) for k in range(20)]
    fat = {"U": 1.0, "Uq": 1.25, "RP": 1.35, "S65": 1.1, "HG": 1.2, "SRPq": 1.22, "SRPi": 1.4, "SRPit": 1.38, "PTC": 1.3}
    g = lambda base, b: base * (1 - 0.30 * math.log(b) + 0.06 * math.log(b) ** 2)  # noqa: E731
    out = []
    for c, nome, n, kk in inst:
        base = 1.0 + 0.004 * n + rng.normal(0, 0.3)
        cols = [(a, 1.0) for a in ARMS1] + [("U", b) for b in NIV7 if b != 1.0] + [("RP", 0.5), ("RP", 2.0)]
        for a, b in cols:
            for sd in (1000, 1001):
                out.append(dict(braco=rot(a, b), conjunto=c, instancia=nome, n_customers=n, seed=sd, viavel=True, gap_pct=g(base, b * fat[a]) + rng.normal(0, 0.15),
                                uso_d="1", uso_r="1", iteracoes=int(10000 * b * (2.3 if a != "U" else 1.0))))
    return pd.DataFrame(out), pd.Series({nome: float(kk) for _c, nome, _n, kk in inst})


def ber_por_instancia(t, a, b0):
    out = {}
    for i, row in t.iterrows():
        g = pav_dec([row[rot("U", b)] for b in NIV7])
        bs, c = b_estrela(g, row[rot(a, b0)], NIV7)
        out[i] = (bs / b0, c)
    return out


def main(ensaio=False):
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 250)
    if ensaio:
        dados, kser = fabricar(np.random.default_rng(7))
    else:
        dados = ler35()
        kser = a26.ler_k()
    t = pivo(dados).copy()
    K = kser.reindex(t.index)
    is_x = pd.Series(t.index.str.startswith("X-n"), index=t.index)
    print(f"=== {len(t)} instancias ({int(is_x.sum())} de X_FRESH, {int((~is_x).sum())} de SYN_REP); gap medio (%) por braco@nivel ===\n{t.mean().round(3).sort_values().to_string()}")
    curva = []
    for b in NIV7:
        c = contraste(t, f"U@{b:g}-U@1", rot("U", b), "U@1", rng, "curva") if b != 1.0 else None
        curva.append(dict(nivel=b, gap_U=t[rot("U", b)].mean(), dif_vs_1=(c or {}).get("dif_pp", 0.0), ic_lo=(c or {}).get("ic_lo", 0.0), ic_hi=(c or {}).get("ic_hi", 0.0)))
    curva = pd.DataFrame(curva)
    alvos = [("RP", 0.5), ("RP", 1.0), ("RP", 2.0)] + [(a, 1.0) for a in ARMS1 if a not in ("U", "RP")]
    ber, amo, g0 = a34.ber_tabela(t, alvos, np.random.default_rng(0), NIV7)
    curva["gap_U_isotonico"] = g0
    print("\n=== curva da uniforme em sete niveis (gap medio; diferenca contra o nivel 1 com IC95%) ===\n" + curva.round(4).to_string(index=False))
    print("\n=== BER na curva de sete niveis (nivel 1 de todos os bracos; RP tambem em 0,5 e 2) ===\n" + ber.round(3).to_string(index=False))
    R = amo[("RP", 2.0)] / amo[("RP", 0.5)]
    lb = ber.set_index(["braco", "nivel"])
    r_pt = lb.loc[("RP", 2.0)].ber / lb.loc[("RP", 0.5)].ber
    lnR = np.log(R)
    p31 = min(1.0, 2 * min(((lnR >= 0).sum() + 1) / (NBOOT + 1), ((lnR <= 0).sum() + 1) / (NBOOT + 1)))
    r90 = np.percentile(R, [5, 95])
    r95 = np.percentile(R, [2.5, 97.5])
    print(f"\n=== R = BER_RP(2) / BER_RP(0,5) = {r_pt:.3f}; IC95% [{r95[0]:.3f}, {r95[1]:.3f}]; IC90% [{r90[0]:.3f}, {r90[1]:.3f}]; p bootstrap (ln R = 0) {p31:.4f}")
    lin31 = dict(grupo="familia", id="H231 lnR", a="BER_RP(2)", b="BER_RP(0,5)", n_inst=len(t), dif_pp=float(np.log(r_pt)), ic_lo=float(np.log(r95[0])), ic_hi=float(np.log(r95[1])), p_bruto=p31)
    fam = com_holm([lin31, contraste(t, "H232 RP@2-U@4", "RP@2", "U@4", rng, "familia"), contraste(t, "H233 U@6-U@3", "U@6", "U@3", rng, "familia")], 3)
    t["curv124"] = t["U@1"] - 2 * t["U@2"] + t["U@4"]
    t["zero"] = 0.0
    expl = [contraste(t, "RP@2-U@6", "RP@2", "U@6", rng, "explor"), contraste(t, "RP@2-U@3", "RP@2", "U@3", rng, "explor"),
            contraste(t, "U@2-U@1", "U@2", "U@1", rng, "explor"), contraste(t, "U@4-U@2", "U@4", "U@2", rng, "explor"), contraste(t, "U@6-U@4", "U@6", "U@4", rng, "explor"),
            contraste(t, "curvatura U@1-2U@2+U@4", "curv124", "zero", rng, "explor")]
    for nome, sub in (("X_FRESH", is_x), ("SYN_REP", ~is_x)):
        expl.append(contraste(t[sub.values], f"RP@2-U@4@{nome}", "RP@2", "U@4", rng, "explor_set", conjunto=nome))
        expl.append(contraste(t[sub.values], f"U@6-U@3@{nome}", "U@6", "U@3", rng, "explor_set", conjunto=nome))
    ex = pd.DataFrame(expl)
    ex["p_holm"], ex["signif_005"] = ex.p_bruto, ex.p_bruto < 0.05
    r = pd.concat([fam, ex], ignore_index=True)
    print("\n=== familia (Holm m=3) e exploratorios ===\n" + r.drop(columns=["grupo", "a", "b"]).round(4).to_string(index=False))
    g = lambda cid: r[r.id.str.startswith(cid + " ")].iloc[0]  # noqa: E731
    l1, l05, l2 = lb.loc[("RP", 1.0)], lb.loc[("RP", 0.5)], lb.loc[("RP", 2.0)]
    av = avaliavel(l05) and avaliavel(l2)
    H = {"H230 R = BER_RP(2) / BER_RP(0,5) com IC90% em [0,87; 1,15]": bool(av and r90[0] > EQ_LO and r90[1] < EQ_HI),
         "H231 R < 1 (Holm m=3)": bool(av and g("H231").p_holm < 0.05 and r_pt < 1),
         "H232 RP@2 - U@4 significativamente positivo (Holm m=3)": bool(g("H232").p_holm < 0.05 and g("H232").dif_pp > 0),
         "H233 U@6 - U@3 significativamente negativo (Holm m=3)": bool(g("H233").p_holm < 0.05 and g("H233").dif_pp < 0)}
    print("\n=== hipoteses (pre-registro, Entrada 176) ===")
    for k, ok in H.items():
        print(f"  {'CONFIRMADA' if ok else 'REFUTADA  '}  {k}")
    print(f"  (avaliabilidade: BER_RP(0,5) {avaliavel(l05)}, BER_RP(2) {avaliavel(l2)}; H230 e H231 {'avaliaveis' if av else 'NAO AVALIAVEIS (contam como nao confirmadas)'})")
    brier = np.mean([(PROB[k.split()[0]] - float(ok)) ** 2 for k, ok in H.items()])
    print(f"  confirmadas: {sum(H.values())} de 4 (esperado no pre-registro: {sum(PROB.values()):.2f}); Brier {brier:.3f}")
    porc = []
    for nome, sub in (("X_FRESH", is_x), ("SYN_REP", ~is_x)):
        bc, _a, _g = a34.ber_tabela(t[sub.values], [(a, 1.0) for a in ARMS1 if a != "U"] + [("RP", 0.5), ("RP", 2.0)], np.random.default_rng(0), NIV7)
        bc.insert(0, "conjunto", nome)
        porc.append(bc)
    porc = pd.concat(porc, ignore_index=True)
    print("\n=== exploratorio: BER por conjunto (curva de sete niveis de cada conjunto) ===\n" + porc.round(3).to_string(index=False))
    corda = []
    gu1, ga = t["U@1"].mean(), t["RP@1"].mean()
    for rr in (0.5, 1.5, 2.0, 3.0, 4.0, 6.0):
        gur = t[rot("U", rr)].mean()
        f = math.exp((ga - gu1) * math.log(rr) / (gur - gu1)) if abs(gur - gu1) > 1e-12 else float("nan")
        corda.append(dict(r=rr, ber_corda=f, ber_curva=l1.ber, vies=f - l1.ber))
    corda = pd.DataFrame(corda)
    print("\n=== exploratorio: BER_RP(1) por corda de dois pontos (nivel 1 e nivel r) contra a curva inteira ===\n" + corda.round(3).to_string(index=False))
    extra = {}
    for b0 in (1.0, 2.0):
        bi = ber_por_instancia(t, "RP", b0)
        vi = pd.Series({i: v for i, (v, _c) in bi.items()})
        ci = pd.Series({i: c for i, (_v, c) in bi.items()})
        rho, p = stats.spearmanr(vi, K)
        tag = f"{b0:g}"
        print(f"=== exploratorio: BER_RP({tag}) por instancia: mediana {vi.median():.3f} (quartis {vi.quantile(0.25):.3f}, {vi.quantile(0.75):.3f}); censuradas: {int((ci == 'alto').sum())} acima, "
              f"{int((ci == 'baixo').sum())} abaixo; Spearman com K {rho:+.3f} (p {p:.4f})")
        extra.update({f"ber{tag}_inst_mediana": vi.median(), f"ber{tag}_inst_q1": vi.quantile(0.25), f"ber{tag}_inst_q3": vi.quantile(0.75), f"ber{tag}_inst_cens_alto": int((ci == "alto").sum()),
                      f"ber{tag}_inst_cens_baixo": int((ci == "baixo").sum()), f"rho{tag}_K": rho, f"p{tag}_K": p})
    it = dados[dados.viavel].groupby("braco").iteracoes.mean()
    xs = np.log(np.array(NIV7))
    it_u = np.array([it[rot("U", b)] for b in NIV7])
    for b0, lin in ((1.0, l1), (2.0, l2)):
        bst = lin.ber * b0
        it_b = float(np.exp(np.interp(math.log(bst), xs, np.log(it_u))))
        rp = it[rot("RP", b0)]
        print(f"=== exploratorio: a uniforme em b* = {bst:.3f} faria cerca de {it_b:.0f} iteracoes, contra {rp:.0f} do RP@{b0:g} (razao {rp / it_b:.2f})")
        extra.update({f"it_U_bstar{b0:g}": it_b, f"it_RP{b0:g}": rp})
    print("=== exploratorio: iteracoes medias: " + ", ".join(f"{k} {it[k]:.0f}" for k in [rot("U", b) for b in NIV7] + ["RP@0.5", "RP@1", "RP@2"]))
    extra.update(dict(R=r_pt, R_ic_lo=r95[0], R_ic_hi=r95[1], R_ic90_lo=r90[0], R_ic90_hi=r90[1], p_lnR=p31, brier=brier))
    extra = pd.DataFrame([extra])
    if not ensaio:
        r.to_csv(RES / "analise_etapa35.csv", index=False)
        ber.to_csv(RES / "analise_etapa35_ber.csv", index=False)
        porc.to_csv(RES / "analise_etapa35_ber_conjunto.csv", index=False)
        curva.to_csv(RES / "analise_etapa35_curva.csv", index=False)
        corda.to_csv(RES / "analise_etapa35_corda.csv", index=False)
        extra.to_csv(RES / "analise_etapa35_extra.csv", index=False)
        pd.DataFrame([dict(hipotese=k, confirmada=bool(ok)) for k, ok in H.items()]).to_csv(RES / "analise_etapa35_hipoteses.csv", index=False)


if __name__ == "__main__":
    main(ensaio="--ensaio" in sys.argv)
