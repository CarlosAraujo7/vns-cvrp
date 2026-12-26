#!/usr/bin/env python3
"""
gerar_figuras.py
================
Gera as figuras do manuscrito (PDF vetorial) a partir dos CSVs brutos:
  fig_forest.pdf     diferencas pareadas (IC95% em dois niveis) dos contrastes "AOS vs. baseline" (Estudos 1-4 e 6)
  fig_estrutura.pdf  gap medio por estrutura de busca (Estudo 2A) em B=800 e B=4000
  fig_pool.pdf       gap medio dos bracos do Estudo 3 em E1 e E2
  fig_operadores.pdf % das avaliacoes de distancia por operador (Estudo 3) e eficiencia (Estudo 4, se existir)
Uso: python gerar_figuras.py
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
RES = AQUI.parent.parent / "results" / "aos_study"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "figure.dpi": 150})
OPS = ["2-Opt", "Move(1)", "Swap(1,1)", "Reloc(1,0)", "Reloc(2,0)", "2-opt*", "Or-opt", "Swap-intra", "CROSS", "SWAP*"]


def _pol(nome):
    for k, v in (("ucb1", "UCB1"), ("eps_greedy", "eps-greedy"), ("prob_matching", "Prob. matching"),
                 ("pmc", "Prob. matching"), ("pmt", "Prob. matching"), ("hgucb", "HG-UCB"), ("static", "static mixture"),
                 ("exp3", "EXP3"), ("_ts", "Thompson"), ("swucb", "SW-UCB"), ("_ap", "Adaptive pursuit"),
                 ("eff2", "Efficiency UCB (C=2)"), ("_eff", "Efficiency UCB (C=1)"),
                 ("ctxts", "Contextual TS"), ("ctxeff", "Contextual TS (efficiency)")):
        if k in nome:
            return v
    return nome


def fig_forest():
    r = pd.read_csv(RES / "analise_robustez.csv")
    r = r[~r.a.isin(["hgucb_literal"]) & ~r.a.str.contains("R5_U") & ~r.b.str.contains("hgucb_cego")
          & ~r.a.str.contains("static")]                 # so politicas adaptativas (a mistura estatica tem tabela propria)
    rot = []
    for _, x in r.iterrows():
        if x.estudo == "E1":
            rot.append(f"Study 1, B={x.nivel}: {_pol(x.a)} vs uniform")
        elif x.estudo == "E2":
            rot.append(f"Study 2, B={x.nivel}: {_pol(x.a)} vs random order (VND)")
        elif x.estudo == "E3":
            term = "LO" if "_LO_" in x.a else "R5"
            rot.append(f"Study 3, E{1 if x.nivel == 1 else 2}, {term}: {_pol(x.a)} vs uniform")
        elif x.estudo == "E4":
            rot.append(f"Study 4, E{1 if x.nivel == 1 else 2}: tuned {_pol(x.a)} vs uniform")
        else:
            rot.append(f"Study 6, E{1 if x.nivel == 1 else 2}: {_pol(x.a)} vs uniform")
    r["rotulo"] = rot
    r = r.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.4, 0.115 * len(r) + 0.8))
    y = np.arange(len(r))
    ax.errorbar(r.dif_pp, y, xerr=[r.dif_pp - r.ic95_2n_lo, r.ic95_2n_hi - r.dif_pp], fmt="none",
                ecolor="0.55", elinewidth=1)
    eq = r["equiv_0.10"].values
    ax.scatter(r.dif_pp[eq], y[eq], s=16, color="k", zorder=3, label=r"equivalent within $\pm0.10$ pp")
    ax.scatter(r.dif_pp[~eq], y[~eq], s=16, facecolors="white", edgecolors="k", zorder=3, label="not equivalent")
    ax.axvline(0, color="k", lw=0.8)
    ax.axvspan(-0.1, 0.1, color="0.92", zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels(r.rotulo, fontsize=6)
    ax.set_xlabel("Gap difference to baseline (pp); bars: 95% two-level bootstrap")
    ax.legend(loc="lower right", frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(AQUI / "fig_forest.pdf")
    plt.close(fig)


def fig_estrutura():
    e1 = pd.read_csv(RES / "full.csv").rename(columns={"politica": "arm"})
    e2 = pd.read_csv(RES / "etapa2_full.csv").rename(columns={"braco": "arm"})
    d = pd.concat([e1[e1.arm.isin(["gvns_classico", "uniforme"])], e2[e2.arm.str.startswith("s2a")]])
    nome = {"s2a_U_best_LO": "Random/best/LO", "s2a_U_shaken_LO": "Random/shaken/LO", "gvns_classico": "Fixed/best/LO\n(classical GVNS)",
            "s2a_FO_shaken_LO": "Fixed/shaken/LO", "s2a_U_best_F40": "Random/best/F40", "uniforme": "Random/shaken/F40\n(original loop)"}
    t = d.groupby(["arm", "B", "instancia"]).gap_pct.mean().groupby(["arm", "B"]).mean().unstack()
    t = t.loc[list(nome)]
    fig, ax = plt.subplots(figsize=(6.0, 2.6))
    x = np.arange(len(t))
    ax.bar(x - 0.2, t[800], 0.4, label="B = 800", color="#7aa6c2")
    ax.bar(x + 0.2, t[4000], 0.4, label="B = 4000", color="#2f5d7c")
    ax.set_xticks(x)
    ax.set_xticklabels([nome[a] for a in t.index], fontsize=6)
    ax.set_ylabel("Mean gap (%)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(AQUI / "fig_estrutura.pdf")
    plt.close(fig)


def fig_pool():
    d = pd.read_csv(RES / "etapa3_full.csv")
    t = d[d.viavel].groupby(["braco", "nivel", "instancia"]).gap_pct.mean().groupby(["braco", "nivel"]).mean().unstack()
    t = t[t.index != "s3_R5_hgucb_cego"].sort_values(5)
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    y = np.arange(len(t))
    ax.barh(y - 0.2, t[1], 0.4, label=r"$E_1$", color="#d9a066")
    ax.barh(y + 0.2, t[5], 0.4, label=r"$E_2$", color="#8a4b1c")
    ax.set_yticks(y)
    ax.set_yticklabels([a.replace("s3_", "") for a in t.index], fontsize=6)
    ax.set_xlabel("Mean gap (%)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(AQUI / "fig_pool.pdf")
    plt.close(fig)


def fig_operadores():
    d = pd.read_csv(RES / "etapa3_full.csv")
    d = d[(d.nivel == 5) & d.braco.isin(["s3_LO_U", "s3_LO_hgucbc", "s3_LO_FOC", "s3_R5_FOC"])]
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    w = 0.2
    for i, b in enumerate(["s3_LO_U", "s3_LO_hgucbc", "s3_LO_FOC", "s3_R5_FOC"]):
        arr = np.array([[int(v) for v in s.split("|")] for s in d[d.braco == b].calls_por_operador])
        ax.bar(np.arange(10) + (i - 1.5) * w, 100 * arr.sum(0) / arr.sum(), w, label=b.replace("s3_", ""))
    ax.set_xticks(np.arange(10))
    ax.set_xticklabels(OPS, rotation=30, fontsize=6)
    ax.set_ylabel("% of distance evaluations")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(AQUI / "fig_operadores.pdf")
    plt.close(fig)


def fig_sintese():
    """Sintese entre estudos: cada ponto e um contraste confirmatorio 'politica adaptativa (ou mistura estatica) - baseline nao adaptativa'
    (diferenca media em pp; negativo = a politica e melhor); verde/vermelho = significativo apos Holm (melhor/pior), cinza = n.s.;
    losangos = alternativas NAO adaptativas contra a uniforme (ordem fixa de custo crescente e pool menor), onde o estudo as tem."""
    import sys
    sys.path.insert(0, str(AQUI))
    import checar_afirmacoes as ca
    t = ca.aos_vs_baseline()
    linhas = [("S1", "Original loop (S1)"), ("S2", "VND: order, policies (S2)"), ("S3", "Ten-operator pool (S3)"),
              ("S4", "Tuned policies, mixture (S4)"), ("S4val", "Synthetic validation (S4)"), ("S6", "Further policy families (S6)"),
              ("S7", "Inside HGS-CVRP (S7)"), ("S10", "Large instances (S10)"), ("S11", "Efficient SWAP* (S11)"), ("S17", "PyVRP ILS (S17)"),
              ("S13", "TSP (S13)"), ("S14", "CVRPTW (S14)")]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    rng = np.random.default_rng(5)
    nlin = len(linhas)
    for k, (cod, rot) in enumerate(linhas):
        y0 = nlin - 1 - k
        d = t[t.estudo == cod]
        if len(d) == 0:
            continue
        cores = np.where((d.dif_pp < 0) & (d.p_holm < 0.05), "#1b9e77", np.where((d.dif_pp > 0) & (d.p_holm < 0.05), "#d95f02", "0.6"))
        ax.scatter(d.dif_pp, y0 + rng.uniform(-0.22, 0.22, len(d)), c=cores, s=14, alpha=0.9, linewidths=0, zorder=3)
        nb, nw = int(((d.dif_pp < 0) & (d.p_holm < 0.05)).sum()), int(((d.dif_pp > 0) & (d.p_holm < 0.05)).sum())
        ax.text(1.55, y0, f"{nb} better, {nw} worse of {len(d)}", va="center", ha="left", fontsize=6.5, color="0.25")
    # alternativas nao adaptativas (losangos)
    alt = []
    o13 = pd.read_csv(RES / "analise_etapa13_ordem.csv") if (RES / "analise_etapa13_ordem.csv").exists() else None
    if o13 is not None:
        for _, r in o13[(o13.a == "FOC_asc") & (o13.b == "U")].iterrows():
            alt.append(("S13", r.dif_pp))
    v13 = pd.read_csv(RES / "analise_etapa13_v.csv") if (RES / "analise_etapa13_v.csv").exists() else None
    if v13 is not None:
        for _, r in v13[v13.grupo == "familiaB"].iterrows():
            alt.append(("S13", -r.dif_pp))
    v14 = pd.read_csv(RES / "analise_etapa14_v.csv") if (RES / "analise_etapa14_v.csv").exists() else None
    if v14 is not None:
        for _, r in v14[(v14.grupo == "familiaC") & (v14.a == "FOC_custo")].iterrows():
            alt.append(("S14", r.dif_pp))
        for _, r in v14[v14.grupo == "familiaB"].iterrows():
            alt.append(("S14", -r.dif_pp))
    pos = {cod: nlin - 1 - k for k, (cod, _r) in enumerate(linhas)}
    for cod, v in alt:
        ax.scatter([v], [pos[cod] - 0.38], marker="D", s=16, c="k", zorder=4, linewidths=0)
    ax.axvline(0, color="0.3", lw=0.8, zorder=1)
    ax.set_yticks(range(nlin))
    ax.set_yticklabels([r for _c, r in linhas][::-1])
    ax.set_xlim(-2.0, 3.4)
    ax.set_xlabel("Policy minus non-adaptive baseline (pp of gap; negative favors the policy)")
    ax.set_ylim(-0.7, nlin - 0.4)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#1b9e77", label="policy better (Holm $p<0.05$)"),
                       Line2D([], [], marker="o", ls="", color="#d95f02", label="policy worse (Holm $p<0.05$)"),
                       Line2D([], [], marker="o", ls="", color="0.6", label="not significant"),
                       Line2D([], [], marker="D", ls="", color="k", label="fixed order / smaller pool vs. uniform")],
              loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=2, fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(AQUI / "fig_sintese.pdf")
    plt.close(fig)


def fig_hibrido():
    """Floresta do hibrido (pesos adaptativos modulados pela mistura ajustada) contra a mistura, nos estudos 18, 19 e 20 (diferenca media pareada em pp, IC95%
    bootstrap sobre instancias; negativo favorece o hibrido), e, no bloco de baixo, os contrastes de esforco total igual do Estudo 20. Sem os arquivos do
    Estudo 20, so o bloco dos Estudos 18 e 19."""
    linhas = []                                     # (rotulo, dif, lo, hi, tipo) tipo: 'descoberta', 'replicacao', 'agregado', 'meta'
    a18 = pd.read_csv(RES / "analise_etapa18.csv")
    r = a18[(a18.grupo == "D") & (a18.a == "tilt") & (a18.b == "static18")].iloc[0]
    linhas.append(("Study 18, Solomon (discovery)", r.dif_pp, r.ic_lo, r.ic_hi, "descoberta"))
    a19 = pd.read_csv(RES / "analise_etapa19.csv")
    for cid, rot in (("tilt-static18@SYN", "Study 19, 48 new synthetic"), ("tilt-static18@SOL", "Study 19, Solomon, new seeds")):
        r = a19[a19.id == cid].iloc[0]
        linhas.append((rot, r.dif_pp, r.ic_lo, r.ic_hi, "replicacao"))
    baixo = []
    f20 = RES / "analise_etapa20.csv"
    if f20.exists():
        a20 = pd.read_csv(f20)
        pick = lambda pref: a20[a20.id.str.startswith(pref)].iloc[0]  # noqa: E731
        for pref, rot in (("H114 ", "Study 20, CVRP (51)"), ("H115 ", "Study 20, TSP (62)")):
            r = pick(pref)
            linhas.append((rot, r.dif_pp, r.ic_lo, r.ic_hi, "replicacao"))
        r = pick("H111 ")
        linhas.append(("Study 20, both problems (113)", r.dif_pp, r.ic_lo, r.ic_hi, "agregado"))
        m = pd.read_csv(RES / "analise_etapa20_meta.csv").set_index("id").loc["4 conjuntos"]
        linhas.append(("Random-effects pool of the four replication sets", m.mu_re, m.ic_lo, m.ic_hi, "meta"))
        for pref, rot, tipo in (("H112 ", "tilt $-$ static65, both problems", "agregado"), ("tilt65-static65@CVRP", "tilt65 $-$ static65, CVRP", "replicacao"),
                                ("tilt65-static65@TSP", "tilt65 $-$ static65, TSP", "replicacao"), ("H119 ", "tilt65 $-$ static65, both problems", "agregado")):
            r = pick(pref)
            baixo.append((rot, r.dif_pp, r.ic_lo, r.ic_hi, tipo))
    todas = linhas + ([("", np.nan, np.nan, np.nan, "sep")] + baixo if baixo else [])
    fig, ax = plt.subplots(figsize=(6.4, 0.30 * len(todas) + 0.9))
    n = len(todas)
    for k, (rot, d, lo, hi, tipo) in enumerate(todas):
        y = n - 1 - k
        if tipo == "sep":
            continue
        cor = {"descoberta": "0.55", "replicacao": "k", "agregado": "#1b5e9b", "meta": "#d95f02"}[tipo]
        ax.plot([lo, hi], [y, y], color=cor, lw=1.3, zorder=2)
        ax.scatter([d], [y], marker="D" if tipo == "meta" else "o", s=26 if tipo != "descoberta" else 22, facecolors="white" if tipo == "descoberta" else cor,
                   edgecolors=cor, zorder=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.axvspan(-0.1, 0.1, color="0.92", zorder=0)
    ax.set_yticks(range(n))
    ax.set_yticklabels([t[0] for t in todas][::-1], fontsize=6.5)
    vals = [v for t in todas if t[4] != "sep" for v in (t[2], t[3])]
    ax.set_xlim(min(min(vals), -0.1) - 0.02, max(max(vals), 0.1) + 0.02)
    if baixo:
        ax.text(ax.get_xlim()[0] + 0.008, n - 1 - len(linhas), "equal total tuning effort", ha="left", va="center", fontsize=6, color="0.35", style="italic")
    ax.set_xlabel("Difference in gap (pp); negative favors the first arm; 95% CI", fontsize=7)
    ax.set_ylim(-0.7, n - 0.4)
    fig.tight_layout()
    fig.savefig(AQUI / "fig_hibrido.pdf")
    plt.close(fig)


def fig_poolsize():
    """Estudo 21: (a) diferenca de gap contra a selecao uniforme em funcao do tamanho do conjunto (P7, P12, P21) para os pesos adaptativos, a mistura de 33 e de 65 avaliacoes, o HG-UCB e
    (em P21) a mistura de 129 avaliacoes, IC95% bootstrap; (b) a diferenca RP - S33 por conjunto; (c) a curva de aprendizado do ajuste (validacao com seeds novas) contra o RP sem ajuste."""
    f = RES / "analise_etapa21.csv"
    if not f.exists():
        return
    aa = pd.read_csv(f).set_index("id")
    K = {"P7": 7, "P12": 12, "P21": 21}
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.3))
    ax = axs[0]
    estilo = {"RP": ("#1b5e9b", "o", "-", "Adaptive weights"), "S33": ("#d95f02", "s", "-", "Mixture, 33 eval."), "S65": ("#d95f02", "^", "--", "Mixture, 65 eval."),
              "HG": ("#1b9e77", "D", ":", "HG-UCB")}
    for arm, (cor, mk, ls, rot) in estilo.items():
        pts = [(K[p], aa.loc[f"{arm}-U@{p}"]) for p in K if f"{arm}-U@{p}" in aa.index]
        if not pts:
            continue
        ax.errorbar([x for x, _ in pts], [r.dif_pp for _, r in pts], yerr=[[r.dif_pp - r.ic_lo for _, r in pts], [r.ic_hi - r.dif_pp for _, r in pts]], color=cor, marker=mk, ls=ls,
                    ms=3.5, lw=1, capsize=2, label=rot)
    fb = RES / "analise_etapa21b.csv"
    if fb.exists() and (RES / "etapa21b_eval_P21.csv").exists():                # S129 so tem ponto proprio se o braco foi executado
        ab = pd.read_csv(fb).set_index("id")
        if "S129-U@P21" in ab.index:
            r = ab.loc["S129-U@P21"]
            ax.errorbar([21.6], [r.dif_pp], yerr=[[r.dif_pp - r.ic_lo], [r.ic_hi - r.dif_pp]], color="#7b3294", marker="v", ms=3.5, lw=1, capsize=2, label="Mixture, 129 eval.")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks([7, 12, 21])
    ax.set_xticklabels(["7", "12", "21"])
    ax.minorticks_off()
    ax.set_xlabel("Operators in the pool", fontsize=7)
    ax.set_ylabel("Gap minus uniform selection (pp)", fontsize=7)
    ax.legend(fontsize=5.5, frameon=False, loc="upper left")
    ax.set_title("(a) against uniform selection", fontsize=7)
    ax = axs[1]
    pts = [(K[p], aa.loc[f"RP-S33@{p}"]) for p in K if f"RP-S33@{p}" in aa.index]
    ax.errorbar([x for x, _ in pts], [r.dif_pp for _, r in pts], yerr=[[r.dif_pp - r.ic_lo for _, r in pts], [r.ic_hi - r.dif_pp for _, r in pts]], color="#1b5e9b", marker="o", ms=3.5, lw=1,
                capsize=2)
    ax.axhline(0, color="k", lw=0.8)
    ax.axhspan(-0.1, 0.1, color="0.92", zorder=0)
    ax.set_xscale("log")
    ax.set_xticks([7, 12, 21])
    ax.set_xticklabels(["7", "12", "21"])
    ax.minorticks_off()
    ax.set_xlabel("Operators in the pool", fontsize=7)
    ax.set_ylabel("Adaptive weights minus 33-eval. mixture (pp)", fontsize=7)
    ax.set_title("(b) negative favors adaptation", fontsize=7)
    ax = axs[2]
    fc = RES / "analise_etapa21_curva.csv"
    if fc.exists():
        c = pd.read_csv(fc)
        c21 = c[c.pool == "P21"]
        fcb = RES / "analise_etapa21b_curva.csv"
        if fcb.exists():
            cb = pd.read_csv(fcb)
            cb = cb[(cb.geracao > 16)]
            c21 = pd.concat([c21, cb[["pool", "geracao", "n_avaliacoes", "gap_ajuste", "gap_validacao"]]], ignore_index=True)
        ax.plot(c21.n_avaliacoes, c21.gap_validacao, color="#d95f02", marker="s", ms=3, lw=1, label="Mixture: validation gap of the incumbent")
        ax.plot(c21[c21.gap_ajuste.notna()].n_avaliacoes, c21[c21.gap_ajuste.notna()].gap_ajuste, color="#d95f02", marker=".", ms=3, lw=0.8, ls=":", label="Mixture: tuning gap (biased)")
        rp = c[(c.pool == "P21")].gap_validacao_RP.iloc[0]
        u = c[(c.pool == "P21")].gap_validacao_U.iloc[0]
        ax.axhline(rp, color="#1b5e9b", lw=1, label="Adaptive weights, no tuning")
        ax.axhline(u, color="0.4", lw=1, ls="--", label="Uniform selection")
        ax.legend(fontsize=5.2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=1)
    ax.set_xlabel("Tuning evaluations of the mixture (P21)", fontsize=7)
    ax.set_ylabel("Gap on the tuning instances (%)", fontsize=7)
    ax.set_title("(c) learning curve of the tuning", fontsize=7)
    for a in axs:
        a.tick_params(labelsize=6.5)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.36)
    fig.savefig(AQUI / "fig_poolsize.pdf")
    plt.close(fig)


def fig_deslocamentos():
    """Estudo 22: floresta de RP - U e de RP - S* (diferenca de gap em pp, IC95% bootstrap) nos cinco regimes de implantacao."""
    f = RES / "analise_etapa22.csv"
    if not f.exists():
        return
    aa = pd.read_csv(f).set_index("id")
    regs = [("cls", "A/B/CMT, 1500 n$^2$"), ("short", "A/B/CMT, 375 n$^2$"), ("longabc", "A/B/CMT, 30000 n$^2$"), ("longx", "X, 6000 n$^2$"), ("acc", "A/B/CMT, record-to-record")]
    fig, ax = plt.subplots(figsize=(6.0, 2.6))
    n = len(regs)
    for k, (reg, rot) in enumerate(regs):
        y = n - 1 - k
        for off, (cid, cor, mk) in zip((0.14, -0.14), ((f"RP-U@{reg}", "#1b5e9b", "o"), (f"RP-S*@{reg}", "#d95f02", "s"))):
            m = aa.loc[[i for i in aa.index if re.fullmatch(r"H\d+ " + re.escape(cid), i)]]
            if not len(m):
                continue
            r = m.iloc[0]
            ax.plot([r.ic_lo, r.ic_hi], [y + off, y + off], color=cor, lw=1.3)
            ax.scatter([r.dif_pp], [y + off], marker=mk, s=22, color=cor, zorder=3, label="Adaptive weights $-$ uniform" if k == 0 and cor == "#1b5e9b" else ("Adaptive weights $-$ largest mixture" if k == 0 else None))
    ax.axvline(0, color="k", lw=0.8)
    ax.axvspan(-0.1, 0.1, color="0.92", zorder=0)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[1] for r in regs][::-1], fontsize=7)
    ax.set_xlabel("Difference in gap (pp); negative favors the adaptive weights; 95% CI", fontsize=7)
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(AQUI / "fig_deslocamentos.pdf")
    plt.close(fig)


def fig_replica():
    """Estudos 26 e 27: (a) floresta de RP - U e de RP - S65 (pp, IC95%) nas 51 instancias de avaliacao do Estudo 21, nas 98 novas (X_FRESH e SYN_REP) e na combinacao de efeito fixo; (b) RP - U em cada
    instancia nova contra o numero de rotas K (escala log), com a media por faixas de K; (c) Estudo 27: RP - U contra o tamanho medio de rota (K manipulado a leiaute fixo), IC95% sobre os leiautes."""
    f26, f27 = RES / "analise_etapa26.csv", RES / "analise_etapa27.csv"
    if not f26.exists():
        return
    import sys
    sys.path.insert(0, str(RES.parent.parent / "estudo_aos"))
    import analisar_etapa26 as a26
    from analisar_etapa16 import pivo
    a26_ = pd.read_csv(f26).set_index("id")
    a21 = pd.read_csv(RES / "analise_etapa21.csv").set_index("id")
    row = lambda tab, pref: tab.loc[[i for i in tab.index if i.startswith(pref)]].iloc[0]  # noqa: E731
    fig, axs = plt.subplots(1, 3 if f27.exists() else 2, figsize=(7.4 if f27.exists() else 5.2, 3.0))
    ax = axs[0]
    meta = pd.read_csv(RES / "analise_etapa26_meta.csv") if (RES / "analise_etapa26_meta.csv").exists() else None
    linhas = []
    class _Linha:
        def __init__(self, dif, lo, hi):
            self.dif_pp, self.ic_lo, self.ic_hi = dif, lo, hi

    def _rp_s65_21():
        if "RP-S65@P21" in a21.index:
            return a21.loc["RP-S65@P21"]
        if "S65-RP@P21" in a21.index:                                       # gravado com o sinal trocado
            x = a21.loc["S65-RP@P21"]
            return _Linha(-x.dif_pp, -x.ic_hi, -x.ic_lo)
        return None

    for nome, r_u, r_s in (("Study 21\n(51 evaluation)", a21.loc["RP-U@P21"], _rp_s65_21()),
                           ("New X\n(200-401 nodes)", row(a26_, "H184 "), None), ("New synthetic", row(a26_, "H185 "), None), ("All 98 new", row(a26_, "H181 "), row(a26_, "H182 "))):
        linhas.append((nome, r_u, r_s))
    ys = np.arange(len(linhas))[::-1]
    for y, (nome, r_u, r_s) in zip(ys, linhas):
        ax.plot([r_u.ic_lo, r_u.ic_hi], [y + 0.13, y + 0.13], color="#1b5e9b", lw=1.3)
        ax.scatter([r_u.dif_pp], [y + 0.13], color="#1b5e9b", s=16, zorder=3)
        if r_s is not None:
            ax.plot([r_s.ic_lo, r_s.ic_hi], [y - 0.13, y - 0.13], color="#d95f02", lw=1.3)
            ax.scatter([r_s.dif_pp], [y - 0.13], color="#d95f02", marker="s", s=16, zorder=3)
    if meta is not None and len(meta):
        m = meta.iloc[0]
        ax.plot([m.ic_lo, m.ic_hi], [-1, -1], color="k", lw=1.3)
        ax.scatter([m.estimativa], [-1], color="k", marker="D", s=16, zorder=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.axvspan(-0.1, 0.1, color="0.92", zorder=0)
    ax.set_yticks(list(ys) + ([-1] if meta is not None and len(meta) else []))
    ax.set_yticklabels([l[0] for l in linhas] + (["Combined\n(fixed effect)"] if meta is not None and len(meta) else []), fontsize=6)
    ax.set_xlabel("Difference in gap (pp)", fontsize=7)
    ax.set_title("(a) replication (blue: vs. uniform; orange: vs. mixture)", fontsize=6.5)
    ax = axs[1]
    d = a26.ler26()
    t = pivo(d)
    K = a26.ler_k().reindex(t.index)
    dif = t["RP"] - t["U"]
    ex = t.index.str.startswith("X-n")
    ax.scatter(K[ex], dif[ex], s=9, color="#1b5e9b", alpha=0.8, linewidths=0, label="New X")
    ax.scatter(K[~ex], dif[~ex], s=9, color="#d95f02", alpha=0.8, linewidths=0, label="New synthetic")
    ax.set_xscale("log")
    ord_ = np.argsort(K.values)
    kk, dd = K.values[ord_], dif.values[ord_]
    cortes = np.array_split(np.arange(len(kk)), 5)
    ax.plot([np.exp(np.mean(np.log(kk[c]))) for c in cortes], [dd[c].mean() for c in cortes], color="k", marker="o", ms=3, lw=1, label="Mean by fifths of K")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Routes of the reference solution (K)", fontsize=7)
    ax.set_ylabel("Adaptive weights $-$ uniform (pp)", fontsize=7)
    ax.set_title("(b) the advantage grows with K", fontsize=7)
    ax.legend(fontsize=5.2, frameon=False, loc="lower left")
    if f27.exists():
        ax = axs[2]
        a27 = pd.read_csv(f27).set_index("id")
        rs = [(4, row(a27, "H190 ")), (10, a27.loc["RP-U@r10"]), (25, a27.loc["RP-U@r25"])]
        res27 = pd.read_csv(RES / "analise_etapa27_resumo.csv").set_index("r")
        ax.errorbar([res27.loc[r, "K"] for r, _ in rs], [x.dif_pp for _, x in rs], yerr=[[x.dif_pp - x.ic_lo for _, x in rs], [x.ic_hi - x.dif_pp for _, x in rs]], color="#1b5e9b", marker="o", ms=3.5, lw=1, capsize=2)
        for r, x in rs:
            ax.annotate(f"r={r}", (res27.loc[r, "K"], x.dif_pp), textcoords="offset points", xytext=(4, 5), fontsize=5.5)
        ax.set_xscale("log")
        ax.set_xticks([6, 10, 20, 40])
        ax.set_xticklabels(["6", "10", "20", "40"])
        ax.minorticks_off()
        ax.axhline(0, color="k", lw=0.8)
        ax.axhspan(-0.1, 0.1, color="0.92", zorder=0)
        ax.set_xlabel("Mean number of routes (capacity varied)", fontsize=7)
        ax.set_ylabel("Adaptive weights $-$ uniform (pp)", fontsize=7)
        ax.set_title("(c) K manipulated at fixed layout", fontsize=7)
    for a in axs:
        a.tick_params(labelsize=6.5)
    fig.tight_layout()
    fig.savefig(AQUI / "fig_replica.pdf")
    plt.close(fig)


def fig_ber():
    """Estudo 34: (a) gap medio da selecao uniforme em funcao do orcamento (escala log; pontos e ajuste isotonico) e os pesos adaptativos (RP) em 0,5, 1 e 2 vezes o orcamento, com a seta horizontal ate
    o orcamento em que a uniforme alcanca o mesmo gap (b* = BER x b0); (b) a BER de cada braco no orcamento 1 com o IC95% bootstrap (a marca vazada indica censura)."""
    fb, fc = RES / "analise_etapa34_ber.csv", RES / "analise_etapa34_curva.csv"
    if not fb.exists():
        return
    ber, cu = pd.read_csv(fb), pd.read_csv(fc)
    ber["censura"] = ber.censura.fillna("")
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axs[0]
    ax.plot(cu.nivel, cu.gap_U_isotonico, color="#1b5e9b", lw=1.2, label="Uniform (isotonic fit)")
    ax.errorbar(cu.nivel, cu.gap_U, yerr=[cu.dif_vs_1 - cu.ic_lo, cu.ic_hi - cu.dif_vs_1], fmt="o", ms=3.5, color="#1b5e9b", capsize=2, lw=0.8, label="Uniform (mean; 95% CI of the difference from 1)")
    rp = ber[ber.braco == "RP"].sort_values("nivel")
    ax.scatter(rp.nivel, rp.gap, color="#d95f02", marker="s", s=22, zorder=4, label="Adaptive weights (RP)")
    for _, r in rp.iterrows():
        b_star = r.ber * r.nivel
        ax.annotate("", xy=(b_star, r.gap), xytext=(r.nivel, r.gap), arrowprops=dict(arrowstyle="->", color="#d95f02", lw=0.9, ls="--" if r.censura else "-"))
        txt = {"alto": "$\\geq$", "baixo": "$\\leq$"}.get(r.censura, "") + f"{r.ber:.2f}x"
        ax.annotate(txt, (np.sqrt(r.nivel * b_star), r.gap), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=6, color="#d95f02")
    ax.set_xscale("log")
    ax.set_xticks(list(cu.nivel))
    ax.set_xticklabels([f"{b:g}" for b in cu.nivel])
    ax.minorticks_off()
    ax.set_xlabel("Budget (multiple of $1500n^2$ distance evaluations)", fontsize=7)
    ax.set_ylabel("Mean gap (%)", fontsize=7)
    ax.set_title("(a) budget needed by uniform selection", fontsize=7)
    ax.legend(fontsize=5.2, frameon=False, loc="upper right")
    ax = axs[1]
    nomes = {"Uq": "Uniform, calibrated removal", "S65": "Tuned static mixture", "HG": "HG-UCB", "SRPq": "Replay, global", "SRPi": "Replay, per instance",
             "SRPit": "Replay, per quarter", "PTC": "Probe-then-commit", "RP": "Adaptive weights"}
    b1 = ber[ber.nivel == 1.0].set_index("braco").reindex([a for a in nomes if a in set(ber.braco)])
    ys = np.arange(len(b1))[::-1]
    for y, (a, r) in zip(ys, b1.iterrows()):
        cor = "#d95f02" if a == "RP" else "0.25"
        ax.plot([r.ic_lo, r.ic_hi], [y, y], color=cor, lw=1.2)
        ax.scatter([r.ber], [y], color="white" if r.censura else cor, edgecolors=cor, s=16, zorder=3)
    ax.axvline(1, color="k", lw=0.8)
    ax.set_yticks(ys)
    ax.set_yticklabels([nomes[a] for a in b1.index], fontsize=6)
    ax.set_xlabel("Budget-equivalence ratio at budget 1", fontsize=7)
    ax.set_title("(b) BER of each arm (95% CI)", fontsize=7)
    for a in axs:
        a.tick_params(labelsize=6.5)
    fig.tight_layout()
    fig.savefig(AQUI / "fig_ber.pdf")
    plt.close(fig)


def fig_ber35(res=None):
    """Estudo 35: gap medio da selecao uniforme em funcao do orcamento na curva de sete niveis (escala log; pontos e ajuste isotonico; 4 e 6 vezes sao deste estudo) e os pesos adaptativos (RP) em
    0,5, 1 e 2 vezes o orcamento, com a seta horizontal ate o orcamento em que a uniforme alcanca o mesmo gap (b* = BER x b0). `res`: pasta dos CSV (padrao RES; o ensaio usa outra)."""
    res = RES if res is None else Path(res)
    fb, fc = res / "analise_etapa35_ber.csv", res / "analise_etapa35_curva.csv"
    if not fb.exists():
        return
    ber, cu = pd.read_csv(fb), pd.read_csv(fc)
    ber["censura"] = ber.censura.fillna("")
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    ax.plot(cu.nivel, cu.gap_U_isotonico, color="#1b5e9b", lw=1.2, label="Uniform (isotonic fit)")
    velho, novo = cu[cu.nivel <= 3.0], cu[cu.nivel > 3.0]
    for parte, mk, rot in ((velho, "o", "Uniform, Studies 26 and 34 (95% CI of the difference from 1)"), (novo, "D", "Uniform, this study")):
        ax.errorbar(parte.nivel, parte.gap_U, yerr=[parte.dif_vs_1 - parte.ic_lo, parte.ic_hi - parte.dif_vs_1], fmt=mk, ms=3.5, color="#1b5e9b", mfc="white" if mk == "D" else "#1b5e9b",
                    capsize=2, lw=0.8, label=rot)
    rp = ber[ber.braco == "RP"].sort_values("nivel")
    ax.scatter(rp.nivel, rp.gap, color="#d95f02", marker="s", s=22, zorder=4, label="Adaptive weights (RP)")
    for _, r in rp.iterrows():
        b_star = r.ber * r.nivel
        ax.annotate("", xy=(b_star, r.gap), xytext=(r.nivel, r.gap), arrowprops=dict(arrowstyle="->", color="#d95f02", lw=0.9, ls="--" if r.censura else "-"))
        txt = {"alto": "$\\geq$", "baixo": "$\\leq$"}.get(r.censura, "") + f"{r.ber:.2f}x"
        ax.annotate(txt, (np.sqrt(r.nivel * b_star), r.gap), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=6, color="#d95f02")
    ax.set_xscale("log")
    ax.set_xticks(list(cu.nivel))
    ax.set_xticklabels([f"{b:g}" for b in cu.nivel])
    ax.minorticks_off()
    ax.set_xlabel("Budget (multiple of $1500n^2$ distance evaluations)", fontsize=7)
    ax.set_ylabel("Mean gap (%)", fontsize=7)
    ax.legend(fontsize=5.2, frameon=False, loc="upper right")
    ax.tick_params(labelsize=6.5)
    fig.tight_layout()
    fig.savefig((AQUI if res == RES else res) / "fig_ber35.pdf")
    plt.close(fig)


def fig_ber36(res=None):
    """Estudo 36: (a) gap medio da selecao uniforme em funcao do orcamento na curva de oito niveis (escala log; pontos e ajuste isotonico; 8 vezes e deste estudo) e os pesos adaptativos (RP) em
    0,5, 1, 2 e 4 vezes o orcamento (4 vezes e deste estudo), com a seta horizontal ate o orcamento em que a uniforme alcanca o mesmo gap (b* = BER x b0); (b) a BER do RP em funcao de b0 com o IC95%
    (um multiplicador constante e uma reta horizontal). `res`: pasta dos CSV (padrao RES; o ensaio usa outra)."""
    res = RES if res is None else Path(res)
    fb, fc = res / "analise_etapa36_ber.csv", res / "analise_etapa36_curva.csv"
    if not fb.exists():
        return
    ber, cu = pd.read_csv(fb), pd.read_csv(fc)
    ber["censura"] = ber.censura.fillna("")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(width_ratios=[1.45, 1]))
    ax.plot(cu.nivel, cu.gap_U_isotonico, color="#1b5e9b", lw=1.2, label="Uniform (isotonic fit)")
    velho, novo = cu[cu.nivel <= 6.0], cu[cu.nivel > 6.0]
    for parte, mk, rot in ((velho, "o", "Uniform, Studies 26, 34 and 35 (95% CI of the difference from 1)"), (novo, "D", "Uniform, this study")):
        ax.errorbar(parte.nivel, parte.gap_U, yerr=[parte.dif_vs_1 - parte.ic_lo, parte.ic_hi - parte.dif_vs_1], fmt=mk, ms=3.5, color="#1b5e9b", mfc="white" if mk == "D" else "#1b5e9b",
                    capsize=2, lw=0.8, label=rot)
    rp = ber[ber.braco == "RP"].sort_values("nivel")
    for parte, cheio, rot in ((rp[rp.nivel < 4.0], True, "Adaptive weights (RP), Studies 26 and 34"), (rp[rp.nivel >= 4.0], False, "Adaptive weights (RP), this study")):
        ax.scatter(parte.nivel, parte.gap, color="#d95f02", facecolors="#d95f02" if cheio else "white", marker="s", s=22, zorder=4, label=rot)
    for _, r in rp.iterrows():
        b_star = r.ber * r.nivel
        ax.annotate("", xy=(b_star, r.gap), xytext=(r.nivel, r.gap), arrowprops=dict(arrowstyle="->", color="#d95f02", lw=0.9, ls="--" if r.censura else "-"))
        txt = {"alto": "$\\geq$", "baixo": "$\\leq$"}.get(r.censura, "") + f"{r.ber:.2f}x"
        ax.annotate(txt, (np.sqrt(r.nivel * b_star), r.gap), textcoords="offset points", xytext=(0, -8), ha="center", fontsize=6, color="#d95f02")
    ax.set_xscale("log")
    ax.set_xticks(list(cu.nivel))
    ax.set_xticklabels([f"{b:g}" for b in cu.nivel])
    ax.minorticks_off()
    ax.set_xlabel("Budget (multiple of $1500n^2$ distance evaluations)", fontsize=7)
    ax.set_ylabel("Mean gap (%)", fontsize=7)
    ax.set_title("(a) budget needed by uniform selection", fontsize=7)
    ax.legend(fontsize=5.0, frameon=False, loc="upper right")
    ax.tick_params(labelsize=6.5)
    bx.errorbar(rp.nivel, rp.ber, yerr=[rp.ber - rp.ic_lo, rp.ic_hi - rp.ber], fmt="s", ms=4, color="#d95f02", capsize=2, lw=0.9)
    for _, r in rp.iterrows():
        if r.censura:
            bx.annotate({"alto": "$\\geq$", "baixo": "$\\leq$"}[r.censura], (r.nivel, r.ber), textcoords="offset points", xytext=(6, 0), fontsize=6, color="#d95f02")
    bx.axhline(1.0, color="0.6", lw=0.7, ls=":")
    bx.set_xscale("log")
    bx.set_xticks(list(rp.nivel))
    bx.set_xticklabels([f"{b:g}" for b in rp.nivel])
    bx.minorticks_off()
    bx.set_xlim(0.4, 5.0)
    bx.set_xlabel("Budget of the adaptive weights, $b_0$", fontsize=7)
    bx.set_ylabel("Budget-equivalence ratio (95% CI)", fontsize=7)
    bx.set_title("(b) BER of the adaptive weights", fontsize=7)
    bx.tick_params(labelsize=6.5)
    fig.tight_layout()
    fig.savefig((AQUI if res == RES else res) / "fig_ber36.pdf")
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig_forest, fig_estrutura, fig_pool, fig_operadores, fig_sintese, fig_hibrido, fig_poolsize, fig_deslocamentos, fig_replica, fig_ber, fig_ber35, fig_ber36):
        f()
        print("ok", f.__name__)
