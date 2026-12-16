#!/usr/bin/env python3
"""
analisar_etapa34.py
===================
Analise do Estudo 34 (razao de equivalencia em orcamento, BER; 98 instancias novas do Estudo 26, P21 do CVRP) conforme o PRE-REGISTRO (diario, Entrada 170).
Unidade = instancia (media das 2 seeds viaveis). Colunas 'braco@nivel' (nivel = multiplo de 1.500 n^2). Curva da uniforme: os gaps MEDIOS (sobre as instancias) de U nos niveis 0,5; 1; 1,5; 2; 3, regressao
isotonica nao crescente (PAV, pesos iguais) e interpolacao LINEAR em ln(nivel) entre os pontos. b*(y) = nivel em que a curva vale y (num trecho plano, o menor nivel); BER_A(b0) = b*(gap medio de A em b0) / b0.
Censura: y acima do gap da uniforme em 0,5 -> b* = 0,5 (cota superior da BER); y abaixo do gap em 3 -> b* = 3 (cota inferior). IC por bootstrap de instancias (10.000, semente 0; a mesma reamostragem
para todas as colunas: a curva inteira e recalculada em cada reamostra; reamostras censuradas entram com a cota) e a fracao censurada e relatada.
  H224 (predicao)                : BER_RP(1) em [1,15; 1,60] (estimativa pontual, nao censurada)
  H225 (equivalencia)            : R = BER_RP(2) / BER_RP(0,5) com IC90% bootstrap dentro de [0,87; 1,15] (modelo de 'multiplicador de orcamento' constante)
  Familia (Holm m=4)             : H226 R < 1 (p bootstrap bilateral de ln R); H227 RP@0,5 - U@1 > 0 (Wilcoxon); H228 curvatura U@0,5 - 2 U@1 + U@2 > 0 (Wilcoxon); H229 RP@2 - U@2 < 0 (Wilcoxon)
  Se a estimativa pontual de uma BER envolvida estiver censurada, ou mais de 5% das reamostras estiverem censuradas, H224-H226 correspondentes sao 'nao avaliaveis' e contam como nao confirmadas.
  Exploratorios                  : atlas da BER no nivel 1 de todos os bracos (U, Uq, RP, S65, HG, SRPq, SRPi, SRPit, PTC), tambem por conjunto (curva propria de cada conjunto); BER_RP em 0,5, 1 e 2;
                                   estimadores de dois pontos (corda entre o nivel 1 e o nivel r) contra a curva inteira; RP - U em cada nivel; a curva da uniforme com IC; BER por instancia (curva isotonica
                                   propria) e Spearman com K; iteracoes da uniforme em b* contra as do RP.
Uso: python estudo_aos/analisar_etapa34.py [--ensaio]   (--ensaio fabrica dados para exercitar o codigo; nada e gravado em results/)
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
import analisar_etapa33 as a33  # noqa: E402

RES = a33.RES
COLS = a26.COLS
NIV_U = (0.5, 1.0, 1.5, 2.0, 3.0)
ARMS1 = ("U", "Uq", "RP", "S65", "HG", "SRPq", "SRPi", "SRPit", "PTC")
PROB = {"H224": 0.65, "H225": 0.15, "H226": 0.40, "H227": 0.80, "H228": 0.75, "H229": 0.85}
NBOOT = 10_000
LIM_CENS = 0.05
EQ_LO, EQ_HI = 0.87, 1.15


def rot(a, nv):
    return f"{a}@{nv:g}"


def ler34():
    d1, _e33 = a33.ler33()
    d1 = d1.copy()
    d1["braco"] = d1.braco.map(lambda a: rot(a, 1.0))
    e = pd.read_csv(RES / "etapa34_eval.csv")
    e["braco"] = [rot(b.replace("s34_", ""), float(nv)) for b, nv in zip(e.braco, e.nivel)]
    return pd.concat([d1[COLS], e[COLS]], ignore_index=True)


def fabricar(rng):
    """ENSAIO: curva conhecida g_U(b) = base (1 - 0,30 ln b + 0,06 ln^2 b); o RP vale a uniforme com 1,35 b; os outros bracos com fatores fixos."""
    inst = [("X_FRESH", f"X-n{200 + 5 * i}-k{10 + i}", 199 + 5 * i, 10 + 2 * i) for i in range(38)] + [("SYN_REP", f"X-synr{k + 1:02d}-n{n + 1}", n, int(n / (4 + k))) for n in (100, 200, 300) for k in range(20)]
    fat = {"U": 1.0, "Uq": 1.25, "RP": 1.35, "S65": 1.1, "HG": 1.2, "SRPq": 1.22, "SRPi": 1.4, "SRPit": 1.38, "PTC": 1.3}
    g = lambda base, b: base * (1 - 0.30 * math.log(b) + 0.06 * math.log(b) ** 2)  # noqa: E731
    out = []
    for c, nome, n, kk in inst:
        base = 1.0 + 0.004 * n + rng.normal(0, 0.3)
        cols = [(a, 1.0) for a in ARMS1] + [("U", b) for b in NIV_U if b != 1.0] + [("RP", 0.5), ("RP", 2.0)]
        for a, b in cols:
            for sd in (1000, 1001):
                out.append(dict(braco=rot(a, b), conjunto=c, instancia=nome, n_customers=n, seed=sd, viavel=True, gap_pct=g(base, b * fat[a]) + rng.normal(0, 0.15),
                                uso_d="1", uso_r="1", iteracoes=int(10000 * b * (2.3 if a != "U" else 1.0))))
    d = pd.DataFrame(out)
    return d, pd.Series({nome: float(kk) for _c, nome, _n, kk in inst})


def pav_dec(y):
    """Regressao isotonica NAO CRESCENTE com pesos iguais (pool adjacent violators)."""
    blocos = []                                                                   # [soma, contagem]
    for v in y:
        blocos.append([float(v), 1])
        while len(blocos) > 1 and blocos[-2][0] / blocos[-2][1] < blocos[-1][0] / blocos[-1][1]:
            s, c = blocos.pop()
            blocos[-1][0] += s
            blocos[-1][1] += c
    out = []
    for s, c in blocos:
        out += [s / c] * c
    return np.array(out)


def b_estrela(g, y, niv=NIV_U):
    """(b*, censura) para a curva isotonica g (nos niveis niv) e o gap alvo y; censura em {'', 'baixo', 'alto'}."""
    x = np.log(np.array(niv))
    if y > g[0]:
        return niv[0], "baixo"                                                    # pior que a uniforme no menor nivel: BER <= niv[0] / b0
    if y < g[-1]:
        return niv[-1], "alto"                                                    # melhor que a uniforme no maior nivel: BER >= niv[-1] / b0
    for k in range(len(g) - 1):
        if g[k] >= y >= g[k + 1]:
            if g[k] == g[k + 1]:
                return float(niv[k]), ""
            return float(math.exp(x[k] + (g[k] - y) / (g[k] - g[k + 1]) * (x[k + 1] - x[k]))), ""
    return niv[-1], "alto"


def ber_tabela(t, alvos, rng, niv=NIV_U):
    """BER de cada (braco, nivel) em alvos; estimativa, IC95% e IC90% bootstrap, fracoes censuradas; e as reamostras (para razoes)."""
    ucols = [rot("U", b) for b in niv]
    allc = ucols + [rot(a, b) for a, b in alvos]
    M = t[allc].to_numpy()
    n = len(M)
    S = rng.integers(0, n, size=(NBOOT, n))
    Mb = M[S].mean(axis=1)                                                        # NBOOT x colunas
    nu = len(ucols)
    linhas, amostras = [], {}
    g0 = pav_dec(M[:, :nu].mean(axis=0))
    gb = np.array([pav_dec(Mb[i, :nu]) for i in range(NBOOT)])
    for j, (a, b0) in enumerate(alvos):
        y0 = M[:, nu + j].mean()
        bs, cs = b_estrela(g0, y0, niv)
        res = [b_estrela(gb[i], Mb[i, nu + j], niv) for i in range(NBOOT)]
        v = np.array([r[0] for r in res]) / b0
        cens = [r[1] for r in res]
        amostras[(a, b0)] = v
        linhas.append(dict(braco=a, nivel=b0, gap=y0, ber=bs / b0, censura=cs, ic_lo=np.percentile(v, 2.5), ic_hi=np.percentile(v, 97.5), ic90_lo=np.percentile(v, 5), ic90_hi=np.percentile(v, 95),
                           frac_cens_baixo=cens.count("baixo") / NBOOT, frac_cens_alto=cens.count("alto") / NBOOT))
    return pd.DataFrame(linhas), amostras, g0


def avaliavel(lin):
    return lin.censura == "" and lin.frac_cens_baixo + lin.frac_cens_alto <= LIM_CENS


def ber_por_instancia(t, a, b0):
    out = {}
    for i, row in t.iterrows():
        g = pav_dec([row[rot("U", b)] for b in NIV_U])
        bs, c = b_estrela(g, row[rot(a, b0)])
        out[i] = (bs / b0, c)
    return out


def main(ensaio=False):
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 250)
    if ensaio:
        dados, kser = fabricar(np.random.default_rng(7))
    else:
        dados = ler34()
        kser = a26.ler_k()
    t = pivo(dados).copy()
    K = kser.reindex(t.index)
    is_x = pd.Series(t.index.str.startswith("X-n"), index=t.index)
    print(f"=== {len(t)} instancias ({int(is_x.sum())} de X_FRESH, {int((~is_x).sum())} de SYN_REP); gap medio (%) por braco@nivel ===\n{t.mean().round(3).sort_values().to_string()}")
    # curva da uniforme
    curva = []
    for b in NIV_U:
        c = contraste(t, f"U@{b:g}-U@1", rot("U", b), "U@1", rng, "curva") if b != 1.0 else None
        curva.append(dict(nivel=b, gap_U=t[rot("U", b)].mean(), dif_vs_1=(c or {}).get("dif_pp", 0.0), ic_lo=(c or {}).get("ic_lo", 0.0), ic_hi=(c or {}).get("ic_hi", 0.0)))
    curva = pd.DataFrame(curva)
    # BER: RP nos tres niveis e o atlas no nivel 1
    alvos = [("RP", 0.5), ("RP", 1.0), ("RP", 2.0)] + [(a, 1.0) for a in ARMS1 if a not in ("U", "RP")]
    ber, amo, g0 = ber_tabela(t, alvos, np.random.default_rng(0))
    curva["gap_U_isotonico"] = g0
    print("\n=== curva da uniforme (gap medio; diferenca contra o nivel 1 com IC95%) ===\n" + curva.round(4).to_string(index=False))
    print("\n=== BER (nivel 1 de todos os bracos; RP tambem em 0,5 e 2) ===\n" + ber.round(3).to_string(index=False))
    R = amo[("RP", 2.0)] / amo[("RP", 0.5)]
    lb = ber.set_index(["braco", "nivel"])
    r_pt = lb.loc[("RP", 2.0)].ber / lb.loc[("RP", 0.5)].ber
    lnR = np.log(R)
    p26 = min(1.0, 2 * min(((lnR >= 0).sum() + 1) / (NBOOT + 1), ((lnR <= 0).sum() + 1) / (NBOOT + 1)))
    r90 = np.percentile(R, [5, 95])
    r95 = np.percentile(R, [2.5, 97.5])
    print(f"\n=== R = BER_RP(2) / BER_RP(0,5) = {r_pt:.3f}; IC95% [{r95[0]:.3f}, {r95[1]:.3f}]; IC90% [{r90[0]:.3f}, {r90[1]:.3f}]; p bootstrap (ln R = 0) {p26:.4f}")
    # familia de Holm m=4
    t["curv"] = t["U@0.5"] - 2 * t["U@1"] + t["U@2"]
    t["zero"] = 0.0
    lin26 = dict(grupo="familia", id="H226 lnR", a="BER_RP(2)", b="BER_RP(0,5)", n_inst=len(t), dif_pp=float(np.log(r_pt)), ic_lo=float(np.log(r95[0])), ic_hi=float(np.log(r95[1])), p_bruto=p26)
    fam = com_holm([lin26, contraste(t, "H227 RP@0.5-U@1", "RP@0.5", "U@1", rng, "familia"), contraste(t, "H228 curvatura", "curv", "zero", rng, "familia"),
                    contraste(t, "H229 RP@2-U@2", "RP@2", "U@2", rng, "familia")], 4)
    expl = [contraste(t, f"RP@{b:g}-U@{b:g}", rot("RP", b), rot("U", b), rng, "explor") for b in (0.5, 1.0, 2.0)]
    expl += [contraste(t, "RP@2-U@3", "RP@2", "U@3", rng, "explor"), contraste(t, "RP@1-U@1.5", "RP@1", "U@1.5", rng, "explor")]
    for nome, sub in (("X_FRESH", is_x), ("SYN_REP", ~is_x)):
        for b in (0.5, 1.0, 2.0):
            expl.append(contraste(t[sub.values], f"RP@{b:g}-U@{b:g}@{nome}", rot("RP", b), rot("U", b), rng, "explor_set", conjunto=nome))
    ex = pd.DataFrame(expl)
    ex["p_holm"], ex["signif_005"] = ex.p_bruto, ex.p_bruto < 0.05
    r = pd.concat([fam, ex], ignore_index=True)
    print("\n=== familia (Holm m=4) e exploratorios ===\n" + r.drop(columns=["grupo", "a", "b"]).round(4).to_string(index=False))
    g = lambda cid: r[r.id.str.startswith(cid + " ")].iloc[0]  # noqa: E731
    l1, l05, l2 = lb.loc[("RP", 1.0)], lb.loc[("RP", 0.5)], lb.loc[("RP", 2.0)]
    av25 = avaliavel(l05) and avaliavel(l2)
    H = {"H224 BER_RP(1) em [1,15; 1,60] (estimativa pontual nao censurada)": bool(avaliavel(l1) and 1.15 <= l1.ber <= 1.60),
         "H225 R = BER_RP(2) / BER_RP(0,5) com IC90% em [0,87; 1,15]": bool(av25 and r90[0] > EQ_LO and r90[1] < EQ_HI),
         "H226 R < 1 (Holm m=4)": bool(av25 and g("H226").p_holm < 0.05 and r_pt < 1),
         "H227 RP@0,5 - U@1 significativamente positivo (Holm m=4)": bool(g("H227").p_holm < 0.05 and g("H227").dif_pp > 0),
         "H228 curvatura U@0,5 - 2 U@1 + U@2 significativamente positiva (Holm m=4)": bool(g("H228").p_holm < 0.05 and g("H228").dif_pp > 0),
         "H229 RP@2 - U@2 significativamente negativo (Holm m=4)": bool(g("H229").p_holm < 0.05 and g("H229").dif_pp < 0)}
    print("\n=== hipoteses (pre-registro, Entrada 170) ===")
    for k, ok in H.items():
        print(f"  {'CONFIRMADA' if ok else 'REFUTADA  '}  {k}")
    print(f"  (avaliabilidade: BER_RP(1) {avaliavel(l1)}, BER_RP(0,5) {avaliavel(l05)}, BER_RP(2) {avaliavel(l2)})")
    brier = np.mean([(PROB[k.split()[0]] - float(ok)) ** 2 for k, ok in H.items()])
    print(f"  confirmadas: {sum(H.values())} de 6 (esperado no pre-registro: {sum(PROB.values()):.2f}); Brier {brier:.3f}")
    # exploratorio: atlas por conjunto (curva propria de cada conjunto)
    porc = []
    for nome, sub in (("X_FRESH", is_x), ("SYN_REP", ~is_x)):
        bc, _a, _g = ber_tabela(t[sub.values], [(a, 1.0) for a in ARMS1 if a != "U"] + [("RP", 0.5), ("RP", 2.0)], np.random.default_rng(0))
        bc.insert(0, "conjunto", nome)
        porc.append(bc)
    porc = pd.concat(porc, ignore_index=True)
    print("\n=== exploratorio: BER por conjunto ===\n" + porc.round(3).to_string(index=False))
    # exploratorio: estimadores de dois pontos (corda em ln b entre o nivel 1 e o nivel r) contra a curva inteira
    corda = []
    gu1, ga = t["U@1"].mean(), t["RP@1"].mean()
    for rr in (0.5, 1.5, 2.0, 3.0):
        gur = t[rot("U", rr)].mean()
        f = math.exp((ga - gu1) * math.log(rr) / (gur - gu1)) if abs(gur - gu1) > 1e-12 else float("nan")
        corda.append(dict(r=rr, ber_corda=f, ber_curva=l1.ber, vies=f - l1.ber))
    corda = pd.DataFrame(corda)
    print("\n=== exploratorio: BER_RP(1) por corda de dois pontos (nivel 1 e nivel r) contra a curva inteira ===\n" + corda.round(3).to_string(index=False))
    # exploratorio: BER por instancia e K
    bi = ber_por_instancia(t, "RP", 1.0)
    vi = pd.Series({i: v for i, (v, _c) in bi.items()})
    ci = pd.Series({i: c for i, (_v, c) in bi.items()})
    rho, p = stats.spearmanr(vi, K)
    print(f"\n=== exploratorio: BER_RP(1) por instancia: mediana {vi.median():.3f} (quartis {vi.quantile(0.25):.3f}, {vi.quantile(0.75):.3f}); censuradas: {int((ci == 'alto').sum())} acima, "
          f"{int((ci == 'baixo').sum())} abaixo; Spearman com K {rho:+.3f} (p {p:.3f})")
    # exploratorio: iteracoes
    it = dados[dados.viavel].groupby("braco").iteracoes.mean()
    xs = np.log(np.array(NIV_U))
    it_u = np.array([it[rot("U", b)] for b in NIV_U])
    it_bstar = float(np.exp(np.interp(math.log(l1.ber), xs, np.log(it_u))))
    print(f"=== exploratorio: iteracoes medias: " + ", ".join(f"{k} {it[k]:.0f}" for k in [rot("U", b) for b in NIV_U] + ["RP@0.5", "RP@1", "RP@2"])
          + f"; a uniforme em b* = {l1.ber:.3f} faria cerca de {it_bstar:.0f} iteracoes, contra {it['RP@1']:.0f} do RP (razao {it['RP@1'] / it_bstar:.2f})")
    extra = pd.DataFrame([dict(R=r_pt, R_ic_lo=r95[0], R_ic_hi=r95[1], R_ic90_lo=r90[0], R_ic90_hi=r90[1], p_lnR=p26, ber_inst_mediana=vi.median(), ber_inst_q1=vi.quantile(0.25),
                                ber_inst_q3=vi.quantile(0.75), ber_inst_cens_alto=int((ci == "alto").sum()), ber_inst_cens_baixo=int((ci == "baixo").sum()), rho_K=rho, p_K=p,
                                it_U_bstar=it_bstar, it_RP1=it["RP@1"], brier=brier)])
    if not ensaio:
        r.to_csv(RES / "analise_etapa34.csv", index=False)
        ber.to_csv(RES / "analise_etapa34_ber.csv", index=False)
        porc.to_csv(RES / "analise_etapa34_ber_conjunto.csv", index=False)
        curva.to_csv(RES / "analise_etapa34_curva.csv", index=False)
        corda.to_csv(RES / "analise_etapa34_corda.csv", index=False)
        extra.to_csv(RES / "analise_etapa34_extra.csv", index=False)
        pd.DataFrame([dict(hipotese=k, confirmada=bool(ok)) for k, ok in H.items()]).to_csv(RES / "analise_etapa34_hipoteses.csv", index=False)


if __name__ == "__main__":
    main(ensaio="--ensaio" in sys.argv)
