#!/usr/bin/env python3
"""
analisar_etapa36.py
===================
Analise do Estudo 36 (os pesos com quatro vezes o orcamento; 98 instancias novas do Estudo 26, P21 do CVRP) conforme o PRE-REGISTRO (diario, Entrada 181).
Mesmas definicoes dos Estudos 34 e 35 (analisar_etapa34.py: PAV nao crescente com pesos iguais, interpolacao LINEAR em ln(nivel), b* no menor nivel de um trecho plano, BER_A(b0) = b* / b0, bootstrap de
instancias 10.000 com semente 0 e a curva recalculada em cada reamostra), com a curva da uniforme em OITO niveis: 0,5; 1; 1,5; 2; 3; 4; 6 (Estudos 26, 34 e 35) e 8 (este estudo). Censura: y acima do gap
em 0,5 -> b* = 0,5; y abaixo do gap em 8 -> b* = 8 (BER_RP(4) >= 2).
  Familia (Holm m=3)     : H234 RP@4 - U@4 < 0 (Wilcoxon: a vantagem persiste com 4x); H235 R4 = BER_RP(4) / BER_RP(0,5) < 1 (p bootstrap bilateral de ln R4); H237 U@8 - U@6 < 0 (Wilcoxon)
  H236 (equivalencia)    : Q = BER_RP(4) / BER_RP(1) com IC90% bootstrap dentro de [0,87; 1,15] (o valor em orcamento e constante do orcamento de referencia em diante)
  Avaliabilidade         : se a estimativa pontual de BER_RP(0,5), BER_RP(1) ou BER_RP(4) estiver censurada, ou mais de 5% das reamostras de uma delas, H235 (0,5 e 4) e H236 (1 e 4) sao 'nao avaliaveis'
                           (contam como nao confirmadas).
  Exploratorios          : a curva da uniforme em oito niveis com IC; a BER do RP em 0,5, 1, 2 e 4 e o atlas do nivel 1 na curva de oito niveis, tambem por conjunto; R2 = BER_RP(2)/BER_RP(0,5) (o R do
                           Estudo 35) na curva de oito niveis; a inclinacao de ln BER_RP contra ln b0 nos quatro niveis do RP (minimos quadrados, IC bootstrap); RP@4 - U@6, RP@4 - U@8 (vale o dobro?),
                           RP@4 - RP@2, U@8 - U@4; RP@4 - U@4 e U@8 - U@6 por conjunto; as cordas de dois pontos (nivel 1 e nivel r, r em {0,5; 1,5; 2; 3; 4; 6; 8}); a BER por instancia do RP em 1, 2
                           e 4 (curva isotonica propria de oito niveis) e o Spearman com K; as iteracoes da uniforme em b* contra as do RP em 1, 2 e 4.
Uso: python estudo_aos/analisar_etapa36.py [--ensaio]   (--ensaio fabrica dados para exercitar o codigo; nada e gravado em results/)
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
import analisar_etapa35 as a35  # noqa: E402

RES = a34.RES
COLS = a34.COLS
NIV8 = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
NIV_RP = (0.5, 1.0, 2.0, 4.0)
ARMS1 = a34.ARMS1
PROB = {"H234": 0.55, "H235": 0.60, "H236": 0.05, "H237": 0.60}
NBOOT = a34.NBOOT
EQ_LO, EQ_HI = a34.EQ_LO, a34.EQ_HI
rot, pav_dec, b_estrela, avaliavel = a34.rot, a34.pav_dec, a34.b_estrela, a34.avaliavel


def ler36():
    d = a35.ler35()
    e = pd.read_csv(RES / "etapa36_eval.csv")
    e["braco"] = [rot(b.replace("s36_", ""), float(nv)) for b, nv in zip(e.braco, e.nivel)]
    return pd.concat([d[COLS], e[COLS]], ignore_index=True)


def fabricar(rng):
    """ENSAIO: a curva conhecida do ensaio dos Estudos 34 e 35 (g_U(b) = base (1 - 0,30 ln b + 0,06 ln^2 b), decrescente ate b = 12); o RP vale a uniforme com 1,35 b em todos os niveis (BER verdadeira
    constante: R4 = Q = 1)."""
    inst = [("X_FRESH", f"X-n{200 + 5 * i}-k{10 + i}", 199 + 5 * i, 10 + 2 * i) for i in range(38)] + [("SYN_REP", f"X-synr{k + 1:02d}-n{n + 1}", n, int(n / (4 + k))) for n in (100, 200, 300) for k in range(20)]
    fat = {"U": 1.0, "Uq": 1.25, "RP": 1.35, "S65": 1.1, "HG": 1.2, "SRPq": 1.22, "SRPi": 1.4, "SRPit": 1.38, "PTC": 1.3}
    g = lambda base, b: base * (1 - 0.30 * math.log(b) + 0.06 * math.log(b) ** 2)  # noqa: E731
    out = []
    for c, nome, n, kk in inst:
        base = 1.0 + 0.004 * n + rng.normal(0, 0.3)
        cols = [(a, 1.0) for a in ARMS1] + [("U", b) for b in NIV8 if b != 1.0] + [("RP", b) for b in NIV_RP if b != 1.0]
        for a, b in cols:
            for sd in (1000, 1001):
                out.append(dict(braco=rot(a, b), conjunto=c, instancia=nome, n_customers=n, seed=sd, viavel=True, gap_pct=g(base, b * fat[a]) + rng.normal(0, 0.15),
                                uso_d="1", uso_r="1", iteracoes=int(10000 * b * (2.3 if a != "U" else 1.0))))
    return pd.DataFrame(out), pd.Series({nome: float(kk) for _c, nome, _n, kk in inst})


def ber_por_instancia(t, a, b0):
    out = {}
    for i, row in t.iterrows():
        g = pav_dec([row[rot("U", b)] for b in NIV8])
        bs, c = b_estrela(g, row[rot(a, b0)], NIV8)
        out[i] = (bs / b0, c)
    return out


def razao(amo, lb, num, den):
    """estimativa pontual, reamostras, IC95%, IC90% e p bootstrap bilateral de ln(razao) = 0 de BER_RP(num) / BER_RP(den)."""
    v = amo[("RP", num)] / amo[("RP", den)]
    pt = lb.loc[("RP", num)].ber / lb.loc[("RP", den)].ber
    lv = np.log(v)
    p = min(1.0, 2 * min(((lv >= 0).sum() + 1) / (NBOOT + 1), ((lv <= 0).sum() + 1) / (NBOOT + 1)))
    return pt, v, np.percentile(v, [2.5, 97.5]), np.percentile(v, [5, 95]), p


def main(ensaio=False):
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 250)
    if ensaio:
        dados, kser = fabricar(np.random.default_rng(7))
    else:
        dados = ler36()
        kser = a26.ler_k()
    t = pivo(dados).copy()
    K = kser.reindex(t.index)
    is_x = pd.Series(t.index.str.startswith("X-n"), index=t.index)
    print(f"=== {len(t)} instancias ({int(is_x.sum())} de X_FRESH, {int((~is_x).sum())} de SYN_REP); gap medio (%) por braco@nivel ===\n{t.mean().round(3).sort_values().to_string()}")
    curva = []
    for b in NIV8:
        c = contraste(t, f"U@{b:g}-U@1", rot("U", b), "U@1", rng, "curva") if b != 1.0 else None
        curva.append(dict(nivel=b, gap_U=t[rot("U", b)].mean(), dif_vs_1=(c or {}).get("dif_pp", 0.0), ic_lo=(c or {}).get("ic_lo", 0.0), ic_hi=(c or {}).get("ic_hi", 0.0)))
    curva = pd.DataFrame(curva)
    alvos = [("RP", b) for b in NIV_RP] + [(a, 1.0) for a in ARMS1 if a not in ("U", "RP")]
    ber, amo, g0 = a34.ber_tabela(t, alvos, np.random.default_rng(0), NIV8)
    curva["gap_U_isotonico"] = g0
    print("\n=== curva da uniforme em oito niveis (gap medio; diferenca contra o nivel 1 com IC95%) ===\n" + curva.round(4).to_string(index=False))
    print("\n=== BER na curva de oito niveis (nivel 1 de todos os bracos; RP tambem em 0,5, 2 e 4) ===\n" + ber.round(3).to_string(index=False))
    lb = ber.set_index(["braco", "nivel"])
    r4, _v4, r4_95, r4_90, p35 = razao(amo, lb, 4.0, 0.5)
    q, _vq, q95, q90, pq = razao(amo, lb, 4.0, 1.0)
    r2, _v2, r2_95, r2_90, p2 = razao(amo, lb, 2.0, 0.5)
    for nome, pt, i95, i90, p in (("R4 = BER_RP(4) / BER_RP(0,5)", r4, r4_95, r4_90, p35), ("Q = BER_RP(4) / BER_RP(1)", q, q95, q90, pq), ("R2 = BER_RP(2) / BER_RP(0,5)", r2, r2_95, r2_90, p2)):
        print(f"=== {nome} = {pt:.3f}; IC95% [{i95[0]:.3f}, {i95[1]:.3f}]; IC90% [{i90[0]:.3f}, {i90[1]:.3f}]; p bootstrap (ln = 0) {p:.4f}")
    xs = np.log(np.array(NIV_RP))
    xc = xs - xs.mean()
    Y = np.log(np.column_stack([amo[("RP", b)] for b in NIV_RP]))
    inc_b = (Y - Y.mean(axis=1, keepdims=True)) @ xc / (xc @ xc)
    inc = float(np.log([lb.loc[("RP", b)].ber for b in NIV_RP]) @ xc / (xc @ xc))
    inc95 = np.percentile(inc_b, [2.5, 97.5])
    print(f"=== inclinacao de ln BER_RP contra ln b0 (niveis 0,5; 1; 2; 4): {inc:+.3f}; IC95% [{inc95[0]:+.3f}, {inc95[1]:+.3f}] (exploratorio)")
    lin35 = dict(grupo="familia", id="H235 lnR4", a="BER_RP(4)", b="BER_RP(0,5)", n_inst=len(t), dif_pp=float(np.log(r4)), ic_lo=float(np.log(r4_95[0])), ic_hi=float(np.log(r4_95[1])), p_bruto=p35)
    fam = com_holm([contraste(t, "H234 RP@4-U@4", "RP@4", "U@4", rng, "familia"), lin35, contraste(t, "H237 U@8-U@6", "U@8", "U@6", rng, "familia")], 3)
    expl = [contraste(t, "RP@4-U@6", "RP@4", "U@6", rng, "explor"), contraste(t, "RP@4-U@8", "RP@4", "U@8", rng, "explor"),
            contraste(t, "RP@4-RP@2", "RP@4", "RP@2", rng, "explor"), contraste(t, "U@8-U@4", "U@8", "U@4", rng, "explor")]
    for nome, sub in (("X_FRESH", is_x), ("SYN_REP", ~is_x)):
        expl.append(contraste(t[sub.values], f"RP@4-U@4@{nome}", "RP@4", "U@4", rng, "explor_set", conjunto=nome))
        expl.append(contraste(t[sub.values], f"U@8-U@6@{nome}", "U@8", "U@6", rng, "explor_set", conjunto=nome))
    ex = pd.DataFrame(expl)
    ex["p_holm"], ex["signif_005"] = ex.p_bruto, ex.p_bruto < 0.05
    r = pd.concat([fam, ex], ignore_index=True)
    print("\n=== familia (Holm m=3) e exploratorios ===\n" + r.drop(columns=["grupo", "a", "b"]).round(4).to_string(index=False))
    g = lambda cid: r[r.id.str.startswith(cid + " ")].iloc[0]  # noqa: E731
    l05, l1, l2, l4 = (lb.loc[("RP", b)] for b in NIV_RP)
    av35 = avaliavel(l05) and avaliavel(l4)
    av36 = avaliavel(l1) and avaliavel(l4)
    H = {"H234 RP@4 - U@4 significativamente negativo (Holm m=3)": bool(g("H234").p_holm < 0.05 and g("H234").dif_pp < 0),
         "H235 R4 = BER_RP(4) / BER_RP(0,5) < 1 (Holm m=3)": bool(av35 and g("H235").p_holm < 0.05 and r4 < 1),
         "H236 Q = BER_RP(4) / BER_RP(1) com IC90% em [0,87; 1,15]": bool(av36 and q90[0] > EQ_LO and q90[1] < EQ_HI),
         "H237 U@8 - U@6 significativamente negativo (Holm m=3)": bool(g("H237").p_holm < 0.05 and g("H237").dif_pp < 0)}
    print("\n=== hipoteses (pre-registro, Entrada 181) ===")
    for k, ok in H.items():
        print(f"  {'CONFIRMADA' if ok else 'NAO CONFIRMADA'}  {k}")
    print(f"  (avaliabilidade: BER_RP(0,5) {avaliavel(l05)}, BER_RP(1) {avaliavel(l1)}, BER_RP(4) {avaliavel(l4)}; H235 {'avaliavel' if av35 else 'NAO AVALIAVEL'}, "
          f"H236 {'avaliavel' if av36 else 'NAO AVALIAVEL'} (nao avaliavel conta como nao confirmada))")
    brier = np.mean([(PROB[k.split()[0]] - float(ok)) ** 2 for k, ok in H.items()])
    print(f"  confirmadas: {sum(H.values())} de 4 (esperado no pre-registro: {sum(PROB.values()):.2f}); Brier {brier:.3f}")
    porc = []
    for nome, sub in (("X_FRESH", is_x), ("SYN_REP", ~is_x)):
        bc, _a, _g = a34.ber_tabela(t[sub.values], [(a, 1.0) for a in ARMS1 if a != "U"] + [("RP", b) for b in NIV_RP if b != 1.0], np.random.default_rng(0), NIV8)
        bc.insert(0, "conjunto", nome)
        porc.append(bc)
    porc = pd.concat(porc, ignore_index=True)
    print("\n=== exploratorio: BER por conjunto (curva de oito niveis de cada conjunto) ===\n" + porc.round(3).to_string(index=False))
    corda = []
    gu1, ga = t["U@1"].mean(), t["RP@1"].mean()
    for rr in (0.5, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0):
        gur = t[rot("U", rr)].mean()
        f = math.exp((ga - gu1) * math.log(rr) / (gur - gu1)) if abs(gur - gu1) > 1e-12 else float("nan")
        corda.append(dict(r=rr, ber_corda=f, ber_curva=l1.ber, vies=f - l1.ber))
    corda = pd.DataFrame(corda)
    print("\n=== exploratorio: BER_RP(1) por corda de dois pontos (nivel 1 e nivel r) contra a curva inteira ===\n" + corda.round(3).to_string(index=False))
    extra = {}
    for b0 in (1.0, 2.0, 4.0):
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
    xl = np.log(np.array(NIV8))
    it_u = np.array([it[rot("U", b)] for b in NIV8])
    for b0, lin in ((1.0, l1), (2.0, l2), (4.0, l4)):
        bst = lin.ber * b0
        it_b = float(np.exp(np.interp(math.log(bst), xl, np.log(it_u))))
        rp = it[rot("RP", b0)]
        print(f"=== exploratorio: a uniforme em b* = {bst:.3f} faria cerca de {it_b:.0f} iteracoes, contra {rp:.0f} do RP@{b0:g} (razao {rp / it_b:.2f})")
        extra.update({f"it_U_bstar{b0:g}": it_b, f"it_RP{b0:g}": rp})
    print("=== exploratorio: iteracoes medias: " + ", ".join(f"{k} {it[k]:.0f}" for k in [rot("U", b) for b in NIV8] + [rot("RP", b) for b in NIV_RP]))
    extra.update(dict(R4=r4, R4_ic_lo=r4_95[0], R4_ic_hi=r4_95[1], R4_ic90_lo=r4_90[0], R4_ic90_hi=r4_90[1], p_lnR4=p35,
                      Q=q, Q_ic_lo=q95[0], Q_ic_hi=q95[1], Q_ic90_lo=q90[0], Q_ic90_hi=q90[1], p_lnQ=pq,
                      R2=r2, R2_ic_lo=r2_95[0], R2_ic_hi=r2_95[1], R2_ic90_lo=r2_90[0], R2_ic90_hi=r2_90[1], p_lnR2=p2,
                      inclinacao=inc, inclinacao_ic_lo=inc95[0], inclinacao_ic_hi=inc95[1], brier=brier))
    extra = pd.DataFrame([extra])
    if not ensaio:
        r.to_csv(RES / "analise_etapa36.csv", index=False)
        ber.to_csv(RES / "analise_etapa36_ber.csv", index=False)
        porc.to_csv(RES / "analise_etapa36_ber_conjunto.csv", index=False)
        curva.to_csv(RES / "analise_etapa36_curva.csv", index=False)
        corda.to_csv(RES / "analise_etapa36_corda.csv", index=False)
        extra.to_csv(RES / "analise_etapa36_extra.csv", index=False)
        pd.DataFrame([dict(hipotese=k, confirmada=bool(ok)) for k, ok in H.items()]).to_csv(RES / "analise_etapa36_hipoteses.csv", index=False)


if __name__ == "__main__":
    main(ensaio="--ensaio" in sys.argv)
