#!/usr/bin/env python3
"""
analisar_etapa33.py
===================
Analise do Estudo 33 (escada de contrafactuais dos pesos adaptativos e o metodo 'sonda e compromisso'; 98 instancias novas do Estudo 26, P21 do CVRP) conforme o PRE-REGISTRO (diario, Entrada 167).
dif = gap(a) - gap(b); negativo = a melhor. Unidade = instancia (media das 2 seeds viaveis); Wilcoxon bilateral pareado; IC95% bootstrap (10.000, semente 0); empate |dif| < 1e-9; MDE = 2,8 DP / raiz(n);
equivalencia = IC90% em +-0,10 pp.
Bracos: do Estudo 26 (reutilizados): U, Uq, RP, S65, HG; do Estudo 30: SRPq (alocacao media global do RP; c* = 1, entao sem escala de q); do Estudo 33: SRPi (alocacao do RP na outra seed da mesma instancia),
SRPit (o mesmo por quarto do orcamento), PTC (RP congelado depois da fracao f* do orcamento).
  Familia A, escada (Holm m=3)  : H218 SRPi - SRPq ; H219 SRPit - SRPi ; H220 RP - SRPit                               [significativamente NEGATIVOS]
  Familia B, metodo (Holm m=2)  : H221 PTC - U ; H222 SRPit - U                                                        [significativamente NEGATIVOS]
  Equivalencia (sem Holm)       : H223 PTC - RP com IC90% em +-0,10 pp
  Exploratorios                 : partes da escada em fracao de RP - U (razao de medias, bootstrap); PTC - SRPit, PTC - Uq, PTC - SRPq, SRPi - U, SRPit - SRPq, SRPi - Uq; por conjunto; distancia L1 entre os
                                  pesos de SRPi e os de SRPq e sua correlacao de Spearman com SRPi - SRPq e com K; perfil de uso do RP por quarto; momento do congelamento do PTC; iteracoes.
Uso: python estudo_aos/analisar_etapa33.py [--ensaio]   (--ensaio fabrica dados para exercitar o codigo; nada e gravado em results/)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analisar_etapa16 import contraste, pivo, com_holm  # noqa: E402
import analisar_etapa21 as a21  # noqa: E402
import analisar_etapa26 as a26  # noqa: E402
from analisar_etapa30 import razao_boot  # noqa: E402

RES = a21.RES
COLS = a26.COLS
ARMS = ("U", "Uq", "RP", "S65", "HG", "SRPq", "SRPi", "SRPit", "PTC")
PROB = {"H218": 0.25, "H219": 0.25, "H220": 0.25, "H221": 0.80, "H222": 0.85, "H223": 0.25}


def ler33():
    d = a26.ler26()
    e30 = pd.read_csv(RES / "etapa30_eval.csv")
    e30 = e30[e30.braco == "s30_SRPq"].copy()
    e30["braco"] = "SRPq"
    e33 = pd.read_csv(RES / "etapa33_eval.csv")
    e33["braco"] = e33.braco.str.replace("s33_", "", regex=False)
    return pd.concat([d, e30[COLS], e33[COLS]], ignore_index=True), e33


def fabricar(rng):
    """ENSAIO: dados fabricados (efeitos conhecidos + ruido) para exercitar o codigo; devolve (dados, K por instancia, e33)."""
    inst = [("X_FRESH", f"X-n{200 + 5 * i}-k{10 + i}", 199 + 5 * i, 10 + 2 * i) for i in range(38)] + [("SYN_REP", f"X-synr{k + 1:02d}-n{n + 1}", n, int(n / (4 + k))) for n in (100, 200, 300) for k in range(20)]
    efeito = {"U": 0.0, "Uq": -0.10, "RP": -0.25, "S65": 0.02, "HG": -0.03, "SRPq": -0.15, "SRPi": -0.18, "SRPit": -0.21, "PTC": -0.22}
    out = []
    for c, nome, n, kk in inst:
        base = 1.0 + 0.004 * n + rng.normal(0, 0.5)
        for a in ARMS:
            for sd in (1000, 1001):
                ud = rng.dirichlet(np.ones(12) * 20)
                out.append(dict(braco=a, conjunto=c, instancia=nome, n_customers=n, seed=sd, viavel=True, gap_pct=base * (1 + efeito[a]) + rng.normal(0, 0.3), uso_d="|".join(f"{x * 1e4:.0f}" for x in ud),
                                uso_r="|".join(["1"] * 9), iteracoes=1000, params=json.dumps({"n_ao_congelar_d": 300} if a == "PTC" else {}),
                                uso_d_fase=";".join("|".join(f"{x * 2500:.0f}" for x in ud) for _ in range(4)), uso_r_fase=";".join("|".join(["1"] * 9) for _ in range(4))))
    d = pd.DataFrame(out)
    return d, pd.Series({nome: float(kk) for _c, nome, _n, kk in inst}), d[d.braco.isin(["SRPi", "SRPit", "PTC"])].copy()


def _vet(s):
    return np.array([float(x) for x in str(s).split("|")])


def main(ensaio=False):
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 250)
    if ensaio:
        dados, kser, e33 = fabricar(np.random.default_rng(7))
        rpf = dados[dados.braco == "RP"]
        w_srpq = np.ones(12) / 12
        fe = 0.25
    else:
        dados, e33 = ler33()
        kser = a26.ler_k()
        rpf = pd.read_csv(RES / "etapa33_rp_fases.csv")
        w_srpq = np.array(json.loads((RES / "etapa30_srpq_pesos.json").read_text())["pesos_d"])
        fe = json.loads((RES / "etapa33_selecao.json").read_text())["f_estrela"]
    t = pivo(dados).copy()
    K = kser.reindex(t.index)
    is_x = pd.Series(t.index.str.startswith("X-n"), index=t.index)
    print(f"=== {len(t)} instancias ({int(is_x.sum())} de X_FRESH, {int((~is_x).sum())} de SYN_REP); f* do PTC = {fe}; gap medio (%) por braco ===\n{t.mean().round(3).sort_values().to_string()}")
    C = lambda cid, a, b, g, sub=None, **kw: contraste(t if sub is None else t[sub.values], cid, a, b, rng, g, **kw)  # noqa: E731
    fa = com_holm([C("H218 SRPi-SRPq", "SRPi", "SRPq", "escada"), C("H219 SRPit-SRPi", "SRPit", "SRPi", "escada"), C("H220 RP-SRPit", "RP", "SRPit", "escada")], 3)
    fb = com_holm([C("H221 PTC-U", "PTC", "U", "metodo"), C("H222 SRPit-U", "SRPit", "U", "metodo")], 2)
    eq = pd.DataFrame([C("H223 PTC-RP", "PTC", "RP", "equivalencia")])
    eq["p_holm"], eq["signif_005"] = eq.p_bruto, eq.p_bruto < 0.05
    expl = []
    for a, b in (("PTC", "SRPit"), ("PTC", "Uq"), ("PTC", "SRPq"), ("SRPi", "U"), ("SRPit", "SRPq"), ("SRPi", "Uq"), ("SRPq", "U"), ("RP", "U"), ("RP", "SRPq"), ("PTC", "S65"), ("PTC", "HG")):
        expl.append(C(f"{a}-{b}", a, b, "explor"))
    for nome, sub in (("X_FRESH", is_x), ("SYN_REP", ~is_x)):
        for a, b in (("SRPi", "SRPq"), ("SRPit", "SRPi"), ("RP", "SRPit"), ("PTC", "RP"), ("PTC", "U")):
            expl.append(C(f"{a}-{b}@{nome}", a, b, "explor_set", sub, conjunto=nome))
    ex = pd.DataFrame(expl)
    ex["p_holm"], ex["signif_005"] = ex.p_bruto, ex.p_bruto < 0.05
    r = pd.concat([fa, fb, eq, ex], ignore_index=True)
    print("\n=== escada (Holm m=3), metodo (Holm m=2), equivalencia e exploratorios ===")
    print(r.drop(columns=["grupo", "a", "b"]).round(4).to_string(index=False))
    g = lambda cid: r[r.id.str.startswith(cid + " ")].iloc[0]  # noqa: E731
    neg = lambda x: bool(x.p_holm < 0.05 and x.dif_pp < 0)  # noqa: E731
    H = {"H218 SRPi - SRPq significativamente negativo (escada, Holm m=3)": neg(g("H218")),
         "H219 SRPit - SRPi significativamente negativo (escada, Holm m=3)": neg(g("H219")),
         "H220 RP - SRPit significativamente negativo (escada, Holm m=3)": neg(g("H220")),
         "H221 PTC - U significativamente negativo (metodo, Holm m=2)": neg(g("H221")),
         "H222 SRPit - U significativamente negativo (metodo, Holm m=2)": neg(g("H222")),
         "H223 PTC - RP equivalente (IC90% em +-0,10 pp)": bool(g("H223").equiv_010)}
    print("\n=== hipoteses (pre-registro, Entrada 167) ===")
    for k, ok in H.items():
        print(f"  {'CONFIRMADA' if ok else 'REFUTADA  '}  {k}")
    brier = np.mean([(PROB[k.split()[0]] - float(ok)) ** 2 for k, ok in H.items()])
    print(f"  confirmadas: {sum(H.values())} de 6 (esperado no pre-registro: {sum(PROB.values()):.2f}); Brier {brier:.3f}")
    # partes da escada em fracao do ganho do RP (exploratorio; a soma das quatro e exatamente 1)
    den = t["RP"] - t["U"]
    esc = []
    for rot, num in (("A: (SRPq - U) / (RP - U), alocacao global", t["SRPq"] - t["U"]), ("I: (SRPi - SRPq) / (RP - U), alocacao por instancia", t["SRPi"] - t["SRPq"]),
                     ("T: (SRPit - SRPi) / (RP - U), perfil no tempo", t["SRPit"] - t["SRPi"]), ("F: (RP - SRPit) / (RP - U), realimentacao", t["RP"] - t["SRPit"]),
                     ("(PTC - U) / (RP - U), metodo", t["PTC"] - t["U"])):
        est, lo, hi = razao_boot(num, den, rng)
        esc.append(dict(parte=rot, estimativa=est, ic_lo=lo, ic_hi=hi))
    esc = pd.DataFrame(esc)
    print("\n=== exploratorio: partes da escada (razao de medias; IC95% por bootstrap de instancias) ===\n" + esc.round(3).to_string(index=False))
    # distancia entre a alocacao por instancia e a global (destruicao) e sua relacao com o ganho por instancia e com K
    dist = {}
    for i, h in rpf.groupby("instancia"):
        u = np.mean([_vet(x) / _vet(x).sum() for x in h.uso_d], axis=0)
        dist[i] = float(np.abs(u - w_srpq).sum())
    dist = pd.Series(dist).reindex(t.index)
    rho_g, p_g = stats.spearmanr(dist, t["SRPi"] - t["SRPq"])
    rho_k, p_k = stats.spearmanr(dist, K)
    print(f"\n=== exploratorio: distancia L1 entre o uso do RP por instancia e os pesos de SRPq (destruicao): media {dist.mean():.3f} [min {dist.min():.3f}, max {dist.max():.3f}]; "
          f"Spearman com SRPi - SRPq {rho_g:+.3f} (p {p_g:.3f}); com K {rho_k:+.3f} (p {p_k:.3f})")
    # perfil de uso do RP por quarto (destruicao): participacao media de cada operador em cada quarto
    perf = []
    for m in range(4):
        v = np.mean([(lambda a: a / a.sum())(_vet(x.split(";")[m])) for x in rpf.uso_d_fase], axis=0)
        perf.append(dict(quarto=m + 1, **{f"d{j}": round(float(v[j]), 3) for j in range(len(v))}))
    perf = pd.DataFrame(perf)
    print("\n=== exploratorio: participacao media dos destruidores no RP por quarto do orcamento ===\n" + perf.to_string(index=False))
    ptc = e33[e33.braco.str.endswith("PTC")]
    nc = ptc.params.apply(lambda s: json.loads(s).get("n_ao_congelar_d"))
    print(f"\n=== exploratorio: o PTC congela depois de {nc.mean():.0f} atualizacoes em media (destruicao); iteracoes medias: "
          + ", ".join(f"{b} {dados[dados.braco == b].iteracoes.mean():.0f}" for b in ("U", "RP", "SRPq", "SRPi", "SRPit", "PTC")))
    disp = pd.DataFrame([dict(dist_media=dist.mean(), rho_dist_ganho=rho_g, p_dist_ganho=p_g, rho_dist_K=rho_k, p_dist_K=p_k, f_estrela=fe, n_congela_d=float(nc.mean()), brier=brier)])
    if not ensaio:
        r.to_csv(RES / "analise_etapa33.csv", index=False)
        esc.to_csv(RES / "analise_etapa33_escada.csv", index=False)
        perf.to_csv(RES / "analise_etapa33_perfil.csv", index=False)
        disp.to_csv(RES / "analise_etapa33_extra.csv", index=False)
        pd.DataFrame([dict(hipotese=k, confirmada=bool(ok)) for k, ok in H.items()]).to_csv(RES / "analise_etapa33_hipoteses.csv", index=False)


if __name__ == "__main__":
    main(ensaio="--ensaio" in sys.argv)
