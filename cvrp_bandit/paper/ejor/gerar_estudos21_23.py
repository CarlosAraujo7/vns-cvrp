#!/usr/bin/env python3
"""
gerar_estudos21_23.py
=====================
Macros (\\num{chave}) e tabelas dos Estudos 21 (tamanho do conjunto de operadores no ALNS do CVRP, com a emenda S129 e o diagnostico S_RP), 22 (deslocamentos de implantacao do conjunto de 21
operadores) e 23 (fidelidade da pontuacao e mecanismo da vantagem dos pesos adaptativos), no modelo de `estudo20()` de gerar_tabelas.py. Chamado por gerar_tabelas.main(); le os CSVs brutos e os
CSVs de analise (analise_etapa21.csv, analise_etapa21b.csv, analise_etapa22.csv, analise_etapa23.csv e os de hipoteses, robustez, tendencia, uso, curva). Cada secao so roda se os arquivos existem.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent.parent / "estudo_aos"))
sys.path.insert(0, str(AQUI.parent.parent / "src"))
import __main__ as _principal  # noqa: E402
# quando gerar_tabelas.py roda como script, `import gerar_tabelas` criaria uma SEGUNDA copia do modulo (com outro dicionario NUM): usa-se o modulo em execucao
gt = _principal if str(getattr(_principal, "__file__", "")).endswith("gerar_tabelas.py") else __import__("gerar_tabelas")

RES = gt.RES
NUM = gt.NUM
COLS = ["braco", "conjunto", "instancia", "n_customers", "seed", "viavel", "gap_pct", "uso_d", "uso_r", "iteracoes", "calls_usadas"]
POOL_N = {"P7": 7, "P12": 12, "P21": 21}


NOME_OP = {"aleatoria": "random", "pior": "worst", "relacionada": "related", "rota": "route", "radial": "radial", "sequencia": "string", "demanda": "demand",
           "aleatoria_leve": "light random", "aleatoria_forte": "heavy random", "pior_leve": "light worst", "relacionada_forte": "heavy related", "rota_pequena": "smallest route",
           "guloso": "greedy", "regret2": "regret-2", "barato": "cheapest", "regret3": "regret-3", "demanda_dec": "decreasing demand", "regret4": "regret-4",
           "longe_primeiro": "farthest first", "barato_ruidoso": "noisy", "blink": "blink"}   # nomes do texto e da legenda de tab_s21w


def chave(i):
    """Chave de macro de um contraste: o numero H da hipotese ou o identificador sanitizado."""
    m = re.match(r"(H\d+) ", i)
    if m:
        return m.group(1)
    return re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9]+", "_", i.replace("*", "star").replace("@", "_"))).strip("_")


def macros_linhas(pref, aa):
    for _, r in aa.iterrows():
        k = chave(r.id)
        gt.macros_contraste(pref, k, r)
        NUM[f"{pref}apr_{k}"] = f"{r.p_bruto:.3f}"
        NUM[f"{pref}mde_{k}"] = f"{r.mde_pp:.2f}"
        NUM[f"{pref}loa_{k}"], NUM[f"{pref}hia_{k}"] = f"{abs(r.ic_lo):.2f}", f"{abs(r.ic_hi):.2f}"


def flags_hipoteses(pref, caminho, primeiro):
    hy = pd.read_csv(caminho)
    for i, (_, r) in enumerate(hy.iterrows()):
        NUM[f"{pref}_h{primeiro + i}_ok"] = "yes" if bool(r.confirmada) else "no"
    NUM[f"{pref}_hconf"] = str(int(hy.confirmada.sum()))
    NUM[f"{pref}_hn"] = str(len(hy))


def piv(d):
    return d[d.viavel].groupby(["braco", "instancia"]).gap_pct.mean().unstack(0).dropna()


def milhar(n):
    return f"{n:,}".replace(",", r"\,")


# ------------------------------------------------------------------------------------------------ Estudo 21
def dados21():
    import analisar_etapa21 as a21
    ref = a21.referencias().assign(iteracoes=np.nan, calls_usadas=np.nan)
    parts = [ref]
    for p in ("P12", "P21"):
        f = RES / f"etapa21_eval_{p}.csv"
        if f.exists():
            d = pd.read_csv(f)
            d["braco"] = d.braco.str.replace(f"s21_{p}_", "", regex=False) + f"@{p}"
            parts.append(d[COLS])
    for arq, pref, novo in (("etapa21b_eval_P21.csv", "s21_P21_", "S129@P21"), ("etapa21c_eval_P21.csv", "s21_P21_", "SRP@P21")):
        f = RES / arq
        if f.exists():
            parts.append(pd.read_csv(f)[COLS].assign(braco=novo))
    d = pd.concat(parts, ignore_index=True)
    nomes = set(d.braco)
    extra = []
    for p in ("P12", "P21"):
        if f"RP@{p}" in nomes and f"RPt@{p}" not in nomes:
            extra.append(d[d.braco == f"RP@{p}"].assign(braco=f"RPt@{p}"))
    if "S65@P21" in nomes and "S129@P21" not in nomes:
        extra.append(d[d.braco == "S65@P21"].assign(braco="S129@P21"))
    return pd.concat([d] + extra, ignore_index=True) if extra else d


def estudo21():
    """Estudo 21 (tamanho do conjunto de operadores). Entradas 136-137 (plano e pre-registro), 139 (emenda 1), 140 (diagnostico S_RP) e as de resultados."""
    if not (RES / "analise_etapa21.csv").exists():
        print("estudo21: sem analise_etapa21.csv, nada gerado")
        return
    d = dados21()
    t = piv(d)
    NUM["s21_n_inst"] = str(len(t))
    ev = {p: pd.read_csv(RES / f"etapa21_eval_{p}.csv") for p in ("P12", "P21") if (RES / f"etapa21_eval_{p}.csv").exists()}
    val = {p: pd.read_csv(RES / f"etapa21_validacao_{p}.csv") for p in ev if (RES / f"etapa21_validacao_{p}.csv").exists()}
    esc = {p: json.loads((RES / f"etapa21_ajuste_escolhidas_{p}.json").read_text()) for p in ev if (RES / f"etapa21_ajuste_escolhidas_{p}.json").exists()}
    NUM["s21_nruns"] = milhar(sum(len(v) for v in ev.values()))
    NUM["s21_valid_runs"] = milhar(sum(len(v) for v in val.values()))
    NUM["s21_tune_runs"] = milhar(sum(len(pd.read_csv(f)) for f in RES.glob("etapa21_ajuste_*_P*.csv")))
    NUM["s21_ninv"] = str(int(sum((~v.viavel).sum() for v in ev.values())))
    for a in t.columns:
        arm, p = a.split("@")
        NUM[f"s21_gap_{p}_{arm}"] = f"{t[a].mean():.3f}"
        NUM[f"s21_g2_{p}_{arm}"] = gt.f2(t[a].mean())
        if f"U@{p}" in t.columns:
            NUM[f"s21_dU_{p}_{arm}"] = gt.sgn((t[a] - t[f"U@{p}"]).mean())
    aa = pd.read_csv(RES / "analise_etapa21.csv")
    macros_linhas("s21", aa)
    flags_hipoteses("s21", RES / "analise_etapa21_hipoteses.csv", 120)
    if (RES / "analise_etapa21b.csv").exists():
        ab = pd.read_csv(RES / "analise_etapa21b.csv")
        macros_linhas("s21", ab)
        hb = pd.read_csv(RES / "analise_etapa21b_hipoteses.csv")
        for i, (_, r) in enumerate(hb.iterrows()):
            NUM[f"s21_h{139 + i}_ok"] = "yes" if bool(r.confirmada) else "no"
        NUM["s21b_hconf"] = str(int(hb.confirmada.sum()))
    rb = pd.read_csv(RES / "analise_etapa21_robustez.csv")
    for _, r in rb[rb.grupo == "robustez"].iterrows():
        h = r.id.split(" ")[0]
        NUM[f"s21rob_{h}_pt"], NUM[f"s21rob_{h}_pperm"] = gt.padj(r.p_t), gt.padj(r.p_perm)
        if not pd.isna(r.get("ic2_lo", np.nan)):
            NUM[f"s21rob_{h}_ci2"] = f"[{gt.plano(r.ic2_lo)}, {gt.plano(r.ic2_hi)}]"
    for h in ("H120", "H121"):
        x = rb[(rb.grupo == "robustez_sem_conjunto") & rb.id.str.startswith(h)]
        if len(x):
            NUM[f"s21rob_{h}_loo_lo"], NUM[f"s21rob_{h}_loo_hi"] = gt.sgn(x.dif_pp.min()), gt.sgn(x.dif_pp.max())
            NUM[f"s21rob_{h}_loo_minp"] = gt.padj(x.p_wilcoxon.max())
    if (RES / "analise_etapa21_tendencia.csv").exists():
        tr = pd.read_csv(RES / "analise_etapa21_tendencia.csv").iloc[0]
        NUM["s21_trend_slope"], NUM["s21_trend_p"] = gt.sgn(tr.media), gt.padj(tr.p_wilcoxon)
        for p in ("P7", "P12", "P21"):
            NUM[f"s21_delta_{p}"] = gt.sgn(tr[f"delta_{p}"])
    # ajuste, selecao, validacao, curva de aprendizado
    for p, e in esc.items():
        traj = {x["geracao"]: x for x in e["trajetoria"]}
        NUM[f"s21_es_{p}_gap0"], NUM[f"s21_es_{p}_gap33"] = f"{traj[0]['gap_ajuste']:.3f}", f"{traj[8]['gap_ajuste']:.3f}"
        NUM[f"s21_es_{p}_gap65"] = f"{traj[16]['gap_ajuste']:.3f}"
        NUM[f"s21_hp_{p}_rho"], NUM[f"s21_hp_{p}_seg"] = f"{e['RPt']['params']['rho']:g}", f"{e['RPt']['params']['segmento']:g}"
        NUM[f"s21_hp_{p}_gap"], NUM[f"s21_hp_{p}_gap0"] = f"{e['RPt']['gap_ajuste']:.3f}", f"{e['RPt']['gap_padrao']:.3f}"
        NUM[f"s21_hp_{p}_changed"] = "yes" if e["RPt"]["mudou"] else "no"
        v = val.get(p)
        if v is not None:
            for a, g in v[v.viavel].groupby("braco").gap_pct.mean().items():
                NUM[f"s21_val_{p}_{a.replace(f's21_{p}_', '').replace(f'val21_{p}_', 'v')}"] = f"{g:.3f}"
    f_b = RES / "etapa21b_ajuste_escolhidas_P21.json"
    if f_b.exists():
        eb = json.loads(f_b.read_text())
        trb = {x["geracao"]: x for x in eb["trajetoria"]}
        NUM["s21_es_P21_gap129"] = f"{trb[32]['gap_ajuste']:.3f}"
        NUM["s21_es_P21_changed129"] = "yes" if eb["S129"]["mudou"] else "no"
    # iteracoes e avaliacoes por iteracao (P21)
    for arm in ("U", "RP", "RPt", "S33", "S65", "HG", "S129", "SRP"):
        h = d[d.braco == f"{arm}@P21"]
        if len(h) and h.iteracoes.notna().all():
            NUM[f"s21_it_{arm}"] = milhar(int(round(h.iteracoes.mean())))
            NUM[f"s21_evit_{arm}"] = milhar(int(round(h.calls_usadas.mean() / h.iteracoes.mean())))
    # uso de operadores (P12 e P21)
    for p in ("P12", "P21"):
        for arm in sorted({a.split("@")[0] for a in d.braco.unique() if a.endswith("@" + p)}):
            g = d[d.braco == f"{arm}@{p}"]
            for col, tag in (("uso_d", "d"), ("uso_r", "r")):
                m = pd.DataFrame(g[col].str.split("|").apply(lambda x: [float(y) for y in x]).tolist()).mean()
                m = 100 * m / m.sum()
                for j, w in enumerate(m):
                    NUM[f"s21_u{tag}_{p}_{arm}_{j}"] = f"{w:.0f}"
    fg = RES / "analise_etapa21_expl_folga.csv"
    if fg.exists():
        for _, r in pd.read_csv(fg).iterrows():
            NUM[f"s21_hr_rho_{r.pool}"], NUM[f"s21_hr_p_{r.pool}"] = f"{r.rho_gap:+.2f}".replace("-", "$-$"), gt.padj(r.p_gap)
            for lab in ("baixo", "medio", "alto"):
                NUM[f"s21_hr_d_{lab}_{r.pool}"], NUM[f"s21_hr_g_{lab}_{r.pool}"] = gt.sgn(r[f"dif_{lab}"]), f"{r[f"gapU_{lab}"]:.2f}"
    # folga corrigida (Entrada 145): correlacao em metades das seeds, folga medida por bracos independentes, reducao relativa e validacao por tamanho
    fm = RES / "analise_folga_metades.csv"
    if fm.exists():
        neg = lambda x: f"{x:+.2f}".replace("-", "$-$")  # noqa: E731
        for _, r in pd.read_csv(fm).iterrows():
            p = r.pool
            NUM[f"hm_half_{p}"], NUM[f"hm_lo_{p}"], NUM[f"hm_hi_{p}"] = neg(r.rho_metades), neg(r.rho_metades_lo), neg(r.rho_metades_hi)
            NUM[f"hm_ind_{p}"], NUM[f"hm_indp_{p}"] = neg(r.rho_outros), gt.padj(r.p_outros)
            NUM[f"hm_rel_{p}"] = f"{-100 * r.rel_mediana:.0f}"
            NUM[f"hm_relrho_{p}"], NUM[f"hm_relp_{p}"] = neg(r.rho_rel), gt.padj(r.p_rel)
    ft = RES / "analise_folga_tamanho.csv"
    if ft.exists():
        f = pd.read_csv(ft)
        v = f[f.conjunto.str.startswith("validacao P21") & (f.classe == "TODAS")].iloc[0]
        NUM["ft_val_dif"], NUM["ft_val_p"], NUM["ft_val_gap"], NUM["ft_val_rel"] = gt.sgn(v.dif_pp), gt.padj(v.p_wilcoxon), f"{v.gap_u:.2f}", f"{-100 * v.rel:.0f}"
    # diagnostico de operadores nulos e perfil de custo
    dg = RES / "etapa21_diag_noop.csv"
    if dg.exists():
        for _, r in pd.read_csv(dg).iterrows():
            NUM[f"s21_noop_{r.destruicao}"] = f"{r.mesma_solucao_pct:.0f}"
            NUM[f"s21_qrem_{r.destruicao}"] = f"{r.clientes_removidos:.0f}"
    tabelas21(d, t, aa, esc, val)


def tabelas21(d, t, aa, esc, val):
    import alns_ext as ax
    # (1) conjuntos e operadores: definicao curta, conjunto de entrada, desempenho sozinho no piloto, taxa de reconstrucao da mesma solucao
    pil = pd.read_csv(RES / "etapa21_piloto.csv")
    sozinho = pil.groupby("rotulo").gap.mean()
    noop = {}
    if (RES / "etapa21_diag_noop.csv").exists():
        noop = pd.read_csv(RES / "etapa21_diag_noop.csv").set_index("destruicao").mesma_solucao_pct.to_dict()
    defs = {"aleatoria": "random customers", "pior": "worst removal gain, $p=3$", "relacionada": "Shaw (distance, demand), $p=6$", "rota": "one random route (at most $q_{\\max}$)",
            "radial": "seed and its nearest customers", "sequencia": "contiguous strings (length $\\le10$) of nearby routes", "demanda": "customers of demand closest to the seed's",
            "aleatoria_leve": "random, $0.4q$", "aleatoria_forte": "random, $2q$", "pior_leve": "worst, $0.4q$", "relacionada_forte": "Shaw, $1.7q$",
            "rota_pequena": "the route with fewest customers", "guloso": "greedy (regret-1)", "regret2": "regret-2", "barato": "random order, best position",
            "regret3": "regret-3", "demanda_dec": "decreasing demand, best position", "regret4": "regret-4", "longe_primeiro": "farthest from depot first",
            "barato_ruidoso": "random order, noisy cost", "blink": "random/demand/far/near order, 1\\% blink"}
    entra = {}
    for p, (D, R) in ax.POOLS.items():
        for i, (n, _f) in enumerate(D):
            entra.setdefault(("D", n), p)
        for i, (n, _f) in enumerate(R):
            entra.setdefault(("R", n), p)
    lin = []
    for tipo, tab in (("D", ax.DESTRUIR_P21), ("R", ax.REPARAR_P21)):
        for n, _f in tab:
            pg = sozinho.get(f"{'D' if tipo == 'D' else 'R'}:{n}", np.nan)
            nz = noop.get(n, np.nan) if tipo == "D" else np.nan
            lin.append(" & ".join([("Destroy" if tipo == "D" else "Repair"), NOME_OP[n], entra[(tipo, n)], defs[n], f"{pg:.2f}" if pg == pg else "---",
                                   f"{nz:.0f}" if nz == nz else "---"]))
    gt.escreve("tab_s21p.tex", gt.tabela(
        "Study 21: the 21 operators of the nested pools (P7 = the first four destroy and three repair operators of Study 9; P12 adds those marked P12; P21 all), the mean gap (\\%) of each "
        "operator used alone in the pilot on the 24 tuning instances (one seed; destroy with regret-2 repair, repair with random destroy) and the share (\\%) of its applications that rebuild "
        "exactly the current solution (diagnostic on three tuning instances). Strings and blinks are simplified versions of those of \\citet{christiaens2020}; radial removal follows \\citet{pisinger2007}.", "tab:s21p", r"Type & Operator & Pool & Definition & Alone (\%) & Same solution (\%)", lin, "llllcc"))
    # (2) bracos por conjunto: esforco, ajuste, validacao, avaliacao, diferenca contra a uniforme
    ARM = [("U", "Uniform selection", 0), ("RP", "Adaptive weights, default", 0), ("RPt", "Adaptive weights, tuned", 33), ("S33", "Static mixture, 33 evaluations", 33),
           ("S65", "Static mixture, 65 evaluations", 65), ("S129", "Static mixture, 129 evaluations", 129), ("SRP", "Static mixture = usage of RP", 0), ("HG", "HG-UCB (Study 9)", 0)]
    lin = []
    s129_proprio = (RES / "etapa21b_eval_P21.csv").exists()
    for p in ("P7", "P12", "P21"):
        if f"U@{p}" not in t.columns:
            continue
        lin.append(r"\multicolumn{6}{l}{\emph{" + f"{p}: {POOL_N[p]} operators, {len(t)} instances" + r"}}")
        for a, nome, nev in ARM:
            if f"{a}@{p}" not in t.columns or (a == "S129" and not s129_proprio):
                continue
            col = t[f"{a}@{p}"]
            u = t[f"U@{p}"]
            dd = col - u
            vg = ""
            if p in val:
                vv = val[p][val[p].viavel & (val[p].braco == f"s21_{p}_{a}")]
                vg = f"{vv.gap_pct.mean():.2f}" if len(vv) else "---"
            lin.append(" & ".join([nome, str(nev), vg if vg else "---", f"{col.mean():.2f}"] + (["---", "---"] if a == "U" else [gt.sgn(dd.mean()), f"{int((dd < -1e-9).sum())}/{int((dd > 1e-9).sum())}"])))
    gt.escreve("tab_s21a.tex", gt.tabela(
        "Study 21: tuning effort (evaluations of the mixture or of the hyperparameters), validation gap (tuning instances, three new seeds; descriptive), evaluation gap (\\%) of each arm in "
        "each pool, difference from uniform selection (pp, descriptive) and wins/losses. The arms of P7 are reused from Studies 9, 12 and 20; S129 and the usage mixture SRP exist only in P21. "
        "An arm that was not run because the search found nothing better is a copy of the arm it equals.", "tab:s21a",
        r"Arm & Evaluations & Validation & Evaluation & $\Delta$ vs.\ uniform & W/L", lin, "lccccc"))
    # (3) contrastes
    rot = [("H120", "Primary", r"RP $-$ S33, P21"), ("H121", "Primary", r"difference of (RP $-$ S33): P21 $-$ P7"), ("H122", "Secondary", r"RPt $-$ S33, P21"),
           ("H123", "Secondary", r"S65 $-$ S33, P21"), ("H124", "Secondary", r"RP $-$ U, P21"), ("H125", "Secondary", r"S33 $-$ U, P21"), ("H126", "Secondary", r"HG $-$ U, P21"),
           ("H127", "Tertiary", r"RP $-$ S33, P12"), ("H128", "Tertiary", r"RPt $-$ S33, P12"), ("H129", "Tertiary", r"difference of (RP $-$ S33): P12 $-$ P7")]
    lin = []
    for cid, g, nome in rot:
        mm = aa[aa.id.str.startswith(cid + " ")]
        if not len(mm):
            continue
        r = mm.iloc[0]
        lin.append(" & ".join([g, nome, f"{gt.sgn(r.dif_pp)} [{gt.sgn(r.ic_lo)}, {gt.sgn(r.ic_hi)}]", gt.padj(r.p_holm), f"{int(r.vit_a)}/{int(r.der_a)}", f"{r.mde_pp:.2f}"]))
    if (RES / "analise_etapa21b.csv").exists():
        ab = pd.read_csv(RES / "analise_etapa21b.csv")
        for cid, nome in (("H139", r"S129 $-$ RP, P21"), ("H140", r"S129 $-$ S65, P21")):
            r = ab[ab.id.str.startswith(cid + " ")].iloc[0]
            lin.append(" & ".join(["Amendment", nome, f"{gt.sgn(r.dif_pp)} [{gt.sgn(r.ic_lo)}, {gt.sgn(r.ic_hi)}]", gt.padj(r.p_bruto), f"{int(r.vit_a)}/{int(r.der_a)}", f"{r.mde_pp:.2f}"]))
    for cid, nome in (("RP-S65@P21", r"RP $-$ S65, P21"), ("RP-U@P12", r"RP $-$ U, P12"), ("S33-U@P12", r"S33 $-$ U, P12"), ("RP-U@P7", r"RP $-$ U, P7"),
                      ("RP-S33@P7", r"RP $-$ S33, P7")):
        m = aa[aa.id == cid]
        if len(m):
            r = m.iloc[0]
            lin.append(" & ".join(["Exploratory", nome, f"{gt.sgn(r.dif_pp)} [{gt.sgn(r.ic_lo)}, {gt.sgn(r.ic_hi)}]", gt.padj(r.p_bruto), f"{int(r.vit_a)}/{int(r.der_a)}", f"{r.mde_pp:.2f}"]))
    gt.escreve("tab_s21f.tex", gt.tabela(
        "Study 21: confirmatory contrasts (mean paired difference in pp [95\\% CI]; Holm-adjusted $p$ for the primary (over two), secondary (over five) and tertiary (over three) tests, "
        "unadjusted for the amendment and the exploratory contrasts; wins/losses of the first-named arm; MDE: minimum detectable effect at 80\\% power).", "tab:s21f",
        r"Test & Contrast & $\Delta$ [CI] & $p$ & W/L & MDE", lin, "llcccc"))
    # (4) curva de aprendizado do ajuste (validacao com seeds novas)
    cv = RES / "analise_etapa21_curva.csv"
    if cv.exists():
        c = pd.read_csv(cv)
        cb = RES / "analise_etapa21b_curva.csv"
        lin = []
        for p in ("P12", "P21"):
            cc = c[c.pool == p]
            for _, r in cc.iterrows():
                lin.append(" & ".join([p, str(int(r.geracao)), str(int(r.n_avaliacoes)), f"{r.gap_ajuste:.3f}", f"{r.gap_validacao:.3f}", f"{r.gap_validacao_RP:.3f}", f"{r.gap_validacao_U:.3f}"]))
        if cb.exists():
            for _, r in pd.read_csv(cb).iterrows():
                if int(r.geracao) > 16:
                    lin.append(" & ".join(["P21", str(int(r.geracao)), str(int(r.n_avaliacoes)), f"{r.gap_ajuste:.3f}", f"{r.gap_validacao:.3f}", "---", "---"]))
        gt.escreve("tab_s21c.tex", gt.tabela(
            "Study 21 (exploratory): learning curve of the tuning of the static mixture. For each generation of the evolution strategy, the evaluations spent, the tuning gap of the incumbent "
            "(selection-biased), its gap on the tuning instances with three new seeds (validation), and the validation gap of the default adaptive weights (RP, no tuning) and of uniform selection.",
            "tab:s21c", r"Pool & Generation & Evaluations & Tuning & Validation & RP & U", lin, "lcccccc"))
    # (5) pesos das misturas e uso do RP (P21)
    if "P21" in esc:
        nd = [n for n, _ in ax.DESTRUIR_P21]
        nr = [n for n, _ in ax.REPARAR_P21]
        lin = []
        mis = [("S33", esc["P21"]["S33"]), ("S65", esc["P21"]["S65"])]
        f_b = RES / "etapa21b_ajuste_escolhidas_P21.json"
        if f_b.exists():
            mis.append(("S129", json.loads(f_b.read_text())["S129"]))
        fs = RES / "etapa21c_srp_pesos.json"
        if fs.exists():
            mis.append(("SRP", json.loads(fs.read_text())))
        for nome, e in mis:
            lin.append(" & ".join([nome, "destroy"] + [f"{100 * w:.0f}" for w in e["pesos_d"]]))
            lin.append(" & ".join([nome, "repair"] + [f"{100 * w:.0f}" for w in e["pesos_r"]] + [""] * (12 - len(e["pesos_r"]))))
        for arm in ("RP",):
            for col, tag in (("d", "destroy"), ("r", "repair")):
                k = 12 if tag == "destroy" else 9
                lin.append(" & ".join([f"{arm} usage", tag] + [NUM.get(f"s21_u{col}_P21_{arm}_{j}", "") for j in range(k)] + [""] * (12 - k)))
        gt.escreve("tab_s21w.tex", gt.tabela(
            "Study 21: probabilities (\\%) of the 12 destroy operators (random, worst, related, route, radial, string, demand, light random, heavy random, light worst, heavy related, smallest route) "
            "and of the nine repair operators (greedy, regret-2, cheapest, regret-3, decreasing demand, regret-4, farthest first, noisy, blink) in the tuned mixtures of P21, and mean usage of the "
            "default adaptive weights in the evaluation runs.", "tab:s21w", "Arm & Kind & " + " & ".join(str(i + 1) for i in range(12)), lin, "ll" + "c" * 12))


# ------------------------------------------------------------------------------------------------ Estudo 22
def estudo22():
    if not (RES / "analise_etapa22.csv").exists():
        print("estudo22: sem analise_etapa22.csv, nada gerado")
        return
    import analisar_etapa22 as a22
    d = a22.completar(pd.concat([a22.ler(r) for r in a22.REG] + [a22.referencia_x()], ignore_index=True))
    abc = d[d.conjunto.isin(["A", "B", "CMT"])]
    tabc, tx = piv(abc), piv(d[d.conjunto == "X"])
    NUM["s22_nruns"] = milhar(sum(len(pd.read_csv(RES / f"etapa22_eval_{r}.csv")) for r in a22.REG))
    NUM["s22_ninv"] = str(int(sum((~pd.read_csv(RES / f"etapa22_eval_{r}.csv").viavel).sum() for r in a22.REG)))
    NUM["s22_n_abc"], NUM["s22_n_x"] = str(len(tabc)), str(len(tx))
    if (RES / "etapa22_rrt_delta0.json").exists():
        NUM["s22_delta0"] = f"{json.loads((RES / 'etapa22_rrt_delta0.json').read_text())['delta0']:g}"
    for pv in (tabc, tx):
        for a in pv.columns:
            arm, reg = a.split("@")
            NUM[f"s22_gap_{reg}_{arm}"] = f"{pv[a].mean():.3f}"
            NUM[f"s22_g2_{reg}_{arm}"] = gt.f2(pv[a].mean())
    aa = pd.read_csv(RES / "analise_etapa22.csv")
    macros_linhas("s22", aa)
    flags_hipoteses("s22", RES / "analise_etapa22_hipoteses.csv", 141)
    tm = pd.read_csv(RES / "analise_etapa22_tamanho.csv").iloc[0]
    NUM["s22_size_rho"], NUM["s22_size_p"] = f"{tm.rho:+.2f}".replace("-", "$-$"), gt.padj(tm.p)
    for _, r in pd.read_csv(RES / "analise_etapa22_uso.csv").iterrows():
        NUM[f"s22_it_{r.regime}_{r.braco}"] = milhar(int(round(r.iteracoes)))
    # tabela de bracos por regime
    nomes = {"cls": "A/B/CMT, $1500n^2$", "short": "A/B/CMT, $375n^2$", "longabc": "A/B/CMT, $30000n^2$", "longx": "X, $6000n^2$", "acc": "A/B/CMT, record-to-record"}
    arms = ["U", "RP", "RPt", "S33", "S65", "S129", "HG"]
    lin = []
    for reg in a22.REGS:
        pv = tx if reg == "longx" else tabc
        cel = []
        for a in arms:
            c = f"{a}@{reg}"
            cel.append(f"{pv[c].mean():.2f}" if c in pv.columns else "---")
        lin.append(" & ".join([nomes[reg]] + cel))
    lin.append(" & ".join(["X, $1500n^2$ (Study 21)"] + [f"{tx[f'{a}@refx'].mean():.2f}" if f"{a}@refx" in tx.columns else "---" for a in arms]))
    gt.escreve("tab_s22a.tex", gt.tabela(
        "Study 22: mean gap (\\%) of the frozen arms of Study 21 (pool of 21 operators) in each deployment regime; the regimes that omit an arm did not run it (RPt, S33 and HG only in the first regime). "
        "A copy of S65 stands for S129 when the continued search found nothing better.", "tab:s22a", "Regime & " + " & ".join(arms), lin, "l" + "c" * len(arms)))
    rot = [(f"H{141 + i}", "Primary", f"RP $-$ U, {nomes[r]}") for i, r in enumerate(a22.REGS)] + [(f"H{146 + i}", "Secondary", f"RP $-$ S*, {nomes[r]}") for i, r in enumerate(a22.REGS)] + [
        ("H151", "Tertiary", "HG $-$ U, A/B/CMT"), ("H152", "Tertiary", "S* $-$ U, A/B/CMT"), ("H153", "Tertiary", "S33 $-$ U, A/B/CMT")]
    lin = []
    for cid, g, nome in rot:
        r = aa[aa.id.str.startswith(cid + " ")].iloc[0]
        lin.append(" & ".join([g, nome, f"{gt.sgn(r.dif_pp)} [{gt.sgn(r.ic_lo)}, {gt.sgn(r.ic_hi)}]", gt.padj(r.p_holm), f"{int(r.vit_a)}/{int(r.der_a)}", f"{r.mde_pp:.2f}"]))
    gt.escreve("tab_s22f.tex", gt.tabela(
        "Study 22: confirmatory contrasts (mean paired difference in pp [95\\% CI]; Holm-adjusted $p$ over five for the primary and the secondary tests and over three for the tertiary ones; "
        "wins/losses of the first-named arm; MDE: minimum detectable effect at 80\\% power). S*: the static mixture of greatest tuning effort.", "tab:s22f",
        r"Test & Contrast & $\Delta$ [CI] & $p$ & W/L & MDE", lin, "llcccc"))


# ------------------------------------------------------------------------------------------------ Estudo 23
def estudo23():
    if not (RES / "analise_etapa23.csv").exists():
        print("estudo23: sem analise_etapa23.csv, nada gerado")
        return
    import analisar_etapa23 as a23
    esc = json.loads((RES / "etapa23_selecao.json").read_text())
    NUM["s23_cstar"] = f"{esc['c_estrela']:g}"
    for k, v in esc["gap_ajuste_Uq"].items():
        NUM[f"s23_calq_{k.replace('.', '')}"] = f"{v:.3f}"
    NUM["s23_prun_d"], NUM["s23_prun_r"] = str(len(esc["podado_destruir"])), str(len(esc["podado_reparar"]))
    NUM["s23_prun_dnames"] = ", ".join(NOME_OP[n] for n in esc["podado_destruir"])
    NUM["s23_prun_rnames"] = ", ".join(NOME_OP[n] for n in esc["podado_reparar"])
    d = pd.concat([a23.referencias(), a23.ler_novo("p21", a23.NOVOS_P21), a23.ler_novo("p7", ("RPh7",))], ignore_index=True)
    if "Uq@P21" not in set(d.braco):
        d = pd.concat([d, d[d.braco == "U@P21"].assign(braco="Uq@P21")], ignore_index=True)
    if "S129@P21" not in set(d.braco):
        d = pd.concat([d, d[d.braco == "S65@P21"].assign(braco="S129@P21")], ignore_index=True)
    t = piv(d)
    NUM["s23_nruns"] = milhar(sum(len(pd.read_csv(RES / f"etapa23_eval_{r}.csv")) for r in ("p21", "p7")))
    for a in t.columns:
        arm, p = a.split("@")
        NUM[f"s23_gap_{p}_{arm}"] = f"{t[a].mean():.3f}"
        NUM[f"s23_g2_{p}_{arm}"] = gt.f2(t[a].mean())
    aa = pd.read_csv(RES / "analise_etapa23.csv")
    macros_linhas("s23", aa)
    flags_hipoteses("s23", RES / "analise_etapa23_hipoteses.csv", 154)
    for arm in ("RPh", "RPsr", "Upr", "Uq", "RP", "U"):
        h = d[d.braco == f"{arm}@P21"]
        if len(h) and h.iteracoes.notna().all():
            NUM[f"s23_it_{arm}"] = milhar(int(round(h.iteracoes.mean())))
        if len(h):
            for col, tag in (("uso_d", "d"), ("uso_r", "r")):
                m = pd.DataFrame(h[col].str.split("|").apply(lambda x: [float(y) for y in x]).tolist()).mean()
                m = 100 * m / m.sum()
                for j, w in enumerate(m):
                    NUM[f"s23_u{tag}_{arm}_{j}"] = f"{w:.0f}"
    arms = [("U", "Uniform selection"), ("S33", "Static mixture, 33 evaluations"), ("S65", "Static mixture, 65 evaluations"), ("S129", "Static mixture, 129 evaluations"),
            ("SRP", "Static mixture = usage of RP"), ("Uq", f"Uniform, removal size $\\times${esc['c_estrela']:g}"), ("Upr", "Uniform on the pruned pool"),
            ("RP", "Adaptive weights (scoring of Studies 9--22)"), ("RPsr", "Adaptive weights without the smallest-route operator"), ("RPh", "Adaptive weights, faithful scoring")]
    lin = [r"\multicolumn{4}{l}{\emph{P21: 21 operators}}"]
    s129_proprio = (RES / "etapa21b_eval_P21.csv").exists()
    for a, nome in arms:
        c = f"{a}@P21"
        if c in t.columns and not (a == "S129" and not s129_proprio):
            dd = t[c] - t["U@P21"]
            lin.append(" & ".join([nome, f"{t[c].mean():.2f}", "---" if a == "U" else gt.sgn(dd.mean()), "---" if a == "U" else f"{int((dd < -1e-9).sum())}/{int((dd > 1e-9).sum())}"]))
    lin.append(r"\multicolumn{4}{l}{\emph{P7: 7 operators}}")
    for a, nome in (("U", "Uniform selection"), ("S33", "Static mixture, 33 evaluations"), ("RP", "Adaptive weights (scoring of Studies 9--22)"), ("RPh7", "Adaptive weights, faithful scoring")):
        c = f"{a}@P7"
        if c in t.columns:
            dd = t[c] - t["U@P7"]
            lin.append(" & ".join([nome, f"{t[c].mean():.2f}", "---" if a == "U" else gt.sgn(dd.mean()), "---" if a == "U" else f"{int((dd < -1e-9).sum())}/{int((dd > 1e-9).sum())}"]))
    gt.escreve("tab_s23a.tex", gt.tabela(
        "Study 23: mean gap (\\%) on the 51 evaluation instances of the arms that test the fidelity of the scoring and the mechanism of the advantage of the adaptive weights, difference from "
        "uniform selection (pp, descriptive) and wins/losses.", "tab:s23a", r"Arm & Gap (\%) & $\Delta$ vs.\ uniform & W/L", lin, "lccc"))
    rot = [("H154", "Primary", r"RPh $-$ U, P21"), ("H155", "Primary", r"RPh $-$ S*, P21"), ("H156", "Primary", r"RPh7 $-$ S33, P7"), ("H157", "Secondary", r"RPh $-$ RP, P21"),
           ("H158", "Secondary", r"RPh7 $-$ RP, P7"), ("H159", "Secondary", r"RP $-$ SRP, P21"), ("H160", "Secondary", r"RP $-$ Upr, P21"), ("H161", "Secondary", r"RP $-$ Uq, P21"),
           ("H162", "Secondary", r"RPsr $-$ RP, P21"), ("H163", "Tertiary", r"SRP $-$ U, P21"), ("H164", "Tertiary", r"Upr $-$ U, P21"), ("H165", "Tertiary", r"Uq $-$ U, P21"),
           ("H166", "Tertiary", r"RPsr $-$ U, P21")]
    lin = []
    for cid, g, nome in rot:
        r = aa[aa.id.str.startswith(cid + " ")].iloc[0]
        lin.append(" & ".join([g, nome, f"{gt.sgn(r.dif_pp)} [{gt.sgn(r.ic_lo)}, {gt.sgn(r.ic_hi)}]", gt.padj(r.p_holm), f"{int(r.vit_a)}/{int(r.der_a)}", f"{r.mde_pp:.2f}"]))
    gt.escreve("tab_s23f.tex", gt.tabela(
        "Study 23: confirmatory contrasts (mean paired difference in pp [95\\% CI]; Holm-adjusted $p$ over three for the primary, six for the secondary and four for the tertiary tests; "
        "wins/losses of the first-named arm; MDE: minimum detectable effect at 80\\% power). S*: the static mixture of greatest tuning effort.", "tab:s23f",
        r"Test & Contrast & $\Delta$ [CI] & $p$ & W/L & MDE", lin, "llcccc"))


# ------------------------------------------------------------------------------------------------ Estudo 24
def estudo24():
    if not (RES / "analise_etapa24.csv").exists():
        print("estudo24: sem analise_etapa24.csv, nada gerado")
        return
    import analisar_etapa23 as a23
    import analisar_etapa24 as a24
    d = pd.concat([a23.referencias(), a23.ler_novo("p21", a23.NOVOS_P21), a24.ler24()], ignore_index=True)
    if "Uq@P21" not in set(d.braco):
        d = pd.concat([d, d[d.braco == "U@P21"].assign(braco="Uq@P21")], ignore_index=True)
    if "S129@P21" not in set(d.braco):
        d = pd.concat([d, d[d.braco == "S65@P21"].assign(braco="S129@P21")], ignore_index=True)
    t = piv(d[d.braco.str.endswith("@P21")])
    NUM["s24_nruns"] = milhar(len(pd.read_csv(RES / "etapa24_eval_P21.csv")))
    for a in t.columns:
        arm = a.split("@")[0]
        NUM[f"s24_gap_{arm}"] = f"{t[a].mean():.3f}"
        NUM[f"s24_g2_{arm}"] = gt.f2(t[a].mean())
        NUM[f"s24_dU_{arm}"] = gt.sgn((t[a] - t["U@P21"]).mean())
    aa = pd.read_csv(RES / "analise_etapa24.csv")
    macros_linhas("s24", aa)
    flags_hipoteses("s24", RES / "analise_etapa24_hipoteses.csv", 167)
    for arm in a24.POL:
        h = d[d.braco == f"{arm}@P21"]
        if len(h) and h.iteracoes.notna().all():
            NUM[f"s24_it_{arm}"] = milhar(int(round(h.iteracoes.mean())))
        for col, tag in (("uso_d", "d"), ("uso_r", "r")):
            m = pd.DataFrame(h[col].str.split("|").apply(lambda x: [float(y) for y in x]).tolist()).mean()
            m = 100 * m / m.sum()
            for j, w in enumerate(m):
                NUM[f"s24_u{tag}_{arm}_{j}"] = f"{w:.0f}"
    for arm in ("U", "RP", "RPh"):
        h = d[d.braco == f"{arm}@P21"]
        if len(h) and h.iteracoes.notna().all():
            NUM[f"s24_it_{arm}"] = milhar(int(round(h.iteracoes.mean())))
    nomes = [("U", "Uniform selection"), ("RPh", "Adaptive weights (faithful scoring)"), ("PM", "Probability matching"), ("EXP3", "EXP3"), ("UCB1", "UCB1"),
             ("TS", "Thompson sampling"), ("EFF", "Efficiency UCB"), ("HG", "HG-UCB (Study 9)"), ("S65", "Static mixture, 65 evaluations")]
    lin = []
    for a, nome in nomes:
        c = f"{a}@P21"
        if c in t.columns:
            dd = t[c] - t["U@P21"]
            lin.append(" & ".join([nome, f"{t[c].mean():.2f}", "---" if a == "U" else gt.sgn(dd.mean()), "---" if a == "U" else f"{int((dd < -1e-9).sum())}/{int((dd > 1e-9).sum())}"]))
    gt.escreve("tab_s24a.tex", gt.tabela(
        "Study 24: mean gap (\\%) on the 51 evaluation instances of the pool of 21 operators of the policy families of Study 9 without tuning and with the faithful scoring, the adaptive "
        "weights, HG-UCB and the mixture of greatest effort; difference from uniform selection (pp, descriptive) and wins/losses.", "tab:s24a", r"Arm & Gap (\%) & $\Delta$ vs.\ uniform & W/L", lin, "lccc"))
    rot = [(f"H{167 + i}", "Primary", f"{p} $-$ U") for i, p in enumerate(a24.POL)] + [(f"H{172 + i}", "Secondary", f"RPh $-$ {p}") for i, p in enumerate(a24.POL)]
    lin = []
    for cid, g, nome in rot:
        r = aa[aa.id.str.startswith(cid + " ")].iloc[0]
        lin.append(" & ".join([g, nome + ", P21", f"{gt.sgn(r.dif_pp)} [{gt.sgn(r.ic_lo)}, {gt.sgn(r.ic_hi)}]", gt.padj(r.p_holm), f"{int(r.vit_a)}/{int(r.der_a)}", f"{r.mde_pp:.2f}"]))
    gt.escreve("tab_s24f.tex", gt.tabela(
        "Study 24: confirmatory contrasts (mean paired difference in pp [95\\% CI]; Holm-adjusted $p$ over five for each family; wins/losses of the first-named arm; MDE: minimum detectable effect "
        "at 80\\% power). RPh: adaptive weights with the faithful scoring.", "tab:s24f", r"Test & Contrast & $\Delta$ [CI] & $p$ & W/L & MDE", lin, "llcccc"))


# ------------------------------------------------------------------------------------------------ Estudo 25
def estudo25():
    if not (RES / "analise_etapa25.csv").exists():
        print("estudo25: sem analise_etapa25.csv, nada gerado")
        return
    import analisar_etapa25 as a25
    d = pd.concat([a25.referencia()] + [a25.ler25(r) for r in a25.REGS], ignore_index=True)
    t = piv(d)
    NUM["s25_nruns"] = milhar(sum(len(pd.read_csv(RES / f"etapa25_eval_{r}.csv")) for r in a25.REGS))
    NUM["s25_n_inst"] = str(len(t))
    for a in t.columns:
        arm, reg = a.split("@")
        NUM[f"s25_gap_{reg}_{arm}"] = f"{t[a].mean():.3f}"
        NUM[f"s25_g2_{reg}_{arm}"] = gt.f2(t[a].mean())
    aa = pd.read_csv(RES / "analise_etapa25.csv")
    macros_linhas("s25", aa)
    flags_hipoteses("s25", RES / "analise_etapa25_hipoteses.csv", 177)
    for _, r in pd.read_csv(RES / "analise_etapa25_folga.csv").iterrows():
        NUM[f"s25_hr_rho_{r.regime}"], NUM[f"s25_hr_p_{r.regime}"] = f"{r.rho_gap:+.2f}".replace("-", "$-$"), gt.padj(r.p_gap)
        NUM[f"s25_hr_gap_{r.regime}"] = f"{r.gap_U:.2f}"
        NUM[f"s25_hr_half_{r.regime}"], NUM[f"s25_hr_halflo_{r.regime}"], NUM[f"s25_hr_halfhi_{r.regime}"] = (f"{r.rho_metades:+.2f}".replace("-", "$-$"), f"{r.rho_metades_lo:+.2f}".replace("-", "$-$"),
                                                                                                          f"{r.rho_metades_hi:+.2f}".replace("-", "$-$"))
        NUM[f"s25_hr_ind_{r.regime}"], NUM[f"s25_hr_indp_{r.regime}"] = f"{r.rho_indep:+.2f}".replace("-", "$-$"), gt.padj(r.p_indep)
        NUM[f"s25_hr_rel_{r.regime}"] = f"{-100 * r.rel_mediana:.0f}"
    nomes = {"ref": "Reference (Study 21): simulated annealing, $1500n^2$", "acc": "Record-to-record travel, $1500n^2$", "short": "Simulated annealing, $375n^2$"}
    lin = []
    for reg in ("ref", "acc", "short"):
        cel = []
        for a in ("U", "RP", "S65"):
            c = f"{a}@{reg}"
            cel.append(f"{t[c].mean():.2f}" if c in t.columns else "---")
        dd = t[f"RP@{reg}"] - t[f"U@{reg}"]
        lin.append(" & ".join([nomes[reg]] + cel + [gt.sgn(dd.mean()), f"{int((dd < -1e-9).sum())}/{int((dd > 1e-9).sum())}"]))
    gt.escreve("tab_s25a.tex", gt.tabela(
        "Study 25: mean gap (\\%) of the frozen arms of Study 21 (pool of 21 operators) on the 51 evaluation instances in two deployment regimes and in the reference regime of Study 21, and the "
        "difference of the adaptive weights from uniform selection (pp) with its wins/losses.", "tab:s25a", r"Regime & U & RP & S65 & RP $-$ U & W/L", lin, "lccccc"))
    rot = [("H177", "Primary", "RP $-$ U, record-to-record"), ("H178", "Primary", "RP $-$ U, $375n^2$"), ("H179", "Secondary", "RP $-$ S65, record-to-record"), ("H180", "Secondary", "RP $-$ S65, $375n^2$")]
    lin = []
    for cid, g, nome in rot:
        r = aa[aa.id.str.startswith(cid + " ")].iloc[0]
        lin.append(" & ".join([g, nome, f"{gt.sgn(r.dif_pp)} [{gt.sgn(r.ic_lo)}, {gt.sgn(r.ic_hi)}]", gt.padj(r.p_holm), f"{int(r.vit_a)}/{int(r.der_a)}", f"{r.mde_pp:.2f}"]))
    gt.escreve("tab_s25f.tex", gt.tabela(
        "Study 25: confirmatory contrasts (mean paired difference in pp [95\\% CI]; Holm-adjusted $p$ over two for each family; wins/losses of the first-named arm; MDE: minimum detectable effect at "
        "80\\% power).", "tab:s25f", r"Test & Contrast & $\Delta$ [CI] & $p$ & W/L & MDE", lin, "llcccc"))
    f_eq = RES / "analise_equivalencia_orcamento.csv"
    if f_eq.exists():
        eq = pd.read_csv(f_eq)
        for tag, sub, arm in (("51", "51 instancias", "RP"), ("51S", "51 instancias", "S65"), ("X", "X (21", "RP"), ("XS", "X (21", "S65"), ("ABC", "A, B e CMT (53): 1x contra 0,25x", "RP")):
            r = eq[(eq.grupo.str.contains(sub, regex=False)) & (eq.braco == arm)].iloc[0]
            NUM[f"s25_eq{tag}_f"] = f"{r.fator:.2f}"
            NUM[f"s25_eq{tag}_ci"] = f"[{r.ic_lo:.2f}, {r.ic_hi:.2f}]"


# ------------------------------------------------------------------------------------------------ Estudo 26
def estudo26():
    if not (RES / "analise_etapa26.csv").exists():
        print("estudo26: sem analise_etapa26.csv, nada gerado")
        return
    import analisar_etapa26 as a26
    d = a26.ler26()
    t = piv(d)
    is_x = t.index.str.startswith("X-n")
    NUM["s26_nruns"] = milhar(len(pd.read_csv(RES / "etapa26_eval.csv")))
    NUM["s26_n_inst"], NUM["s26_nx"], NUM["s26_ns"] = str(len(t)), str(int(is_x.sum())), str(int((~is_x).sum()))
    for a in t.columns:
        NUM[f"s26_gap_{a}"] = f"{t[a].mean():.3f}"
        NUM[f"s26_gx_{a}"], NUM[f"s26_gs_{a}"] = gt.f2(t[a][is_x].mean()), gt.f2(t[a][~is_x].mean())
        NUM[f"s26_dU_{a}"] = gt.sgn((t[a] - t["U"]).mean())
    aa = pd.read_csv(RES / "analise_etapa26.csv")
    macros_linhas("s26", aa)
    flags_hipoteses("s26", RES / "analise_etapa26_hipoteses.csv", 181)
    neg = lambda x: f"{x:+.2f}".replace("-", "$-$")  # noqa: E731
    for _, r in pd.read_csv(RES / "analise_etapa26_folga.csv").iterrows():
        c = r.conjunto
        NUM[f"s26_rel_{c}"] = f"{-100 * r.rel_mediana:.0f}"
        NUM[f"s26_rhoind_{c}"], NUM[f"s26_pind_{c}"] = neg(r.rho_folga_indep), gt.padj(r.p_folga_indep)
        NUM[f"s26_rhosame_{c}"], NUM[f"s26_psame_{c}"] = neg(r.rho_folga_mesmas), gt.padj(r.p_folga_mesmas)
        NUM[f"s26_rhon_{c}"], NUM[f"s26_pn_{c}"] = neg(r.rho_tamanho), gt.padj(r.p_tamanho)
        NUM[f"s26_relrho_{c}"], NUM[f"s26_relp_{c}"] = neg(r.rho_rel_folga), gt.padj(r.p_rel_folga)
        NUM[f"s26_gapU_{c}"] = f"{r.gap_U:.2f}"
    f_meta = RES / "analise_etapa26_meta.csv"
    if f_meta.exists():
        for k, (_, r) in zip(("meta", "meta3", "metaS", "metaHG", "metaM", "metaUq"), pd.read_csv(f_meta).iterrows()):
            NUM[f"s26_{k}_est"], NUM[f"s26_{k}_lo"], NUM[f"s26_{k}_hi"] = gt.sgn(r.estimativa), gt.sgn(r.ic_lo), gt.sgn(r.ic_hi)
            NUM[f"s26_{k}_ci"] = f"[{gt.plano(r.ic_lo)}, {gt.plano(r.ic_hi)}]"
            NUM[f"s26_{k}_i2"], NUM[f"s26_{k}_pq"] = f"{100 * r.I2:.0f}", gt.padj(r.p_Q)
    nomes_mod = {"K": "K", "n": "n", "clientes por rota": "cpr", "log razao de iteracoes RP/U": "lr", "K | n": "Kn", "n | K": "nK", "corr(K, n)": "Kcorr"}
    for _, r in pd.read_csv(RES / "analise_etapa26_moderadores.csv").iterrows():
        k = nomes_mod.get(r.moderador)
        if k is not None and pd.notna(r.rho):
            NUM[f"s26_mod_{r.conjunto}_{k}"], NUM[f"s26_modp_{r.conjunto}_{k}"] = neg(r.rho), gt.padj(r.p)
    for _, r in pd.read_csv(RES / "analise_etapa26_uso.csv").iterrows():
        NUM[f"s26_it_{r.conjunto}_{r.braco}"] = milhar(int(round(r.iteracoes)))
    # tabelas
    nomes = [("U", "Uniform selection"), ("Uq", "Uniform, scaled removal size"), ("RP", "Adaptive weights"), ("S65", "Static mixture, 65 evaluations"), ("HG", "HG-UCB")]
    lin = []
    for a, nome in nomes:
        dd = t[a] - t["U"]
        lin.append(" & ".join([nome, f"{t[a][is_x].mean():.2f}", f"{t[a][~is_x].mean():.2f}", f"{t[a].mean():.2f}", "---" if a == "U" else gt.sgn(dd.mean()), "---" if a == "U" else f"{int((dd < -1e-9).sum())}/{int((dd > 1e-9).sum())}"]))
    gt.escreve("tab_s26a.tex", gt.tabela(
        "Study 26: mean gap (\\%) on the 98 new instances (\\num{s26_nx} instances X of 200 to 401 nodes and \\num{s26_ns} synthetic instances) of the frozen arms of Study~21; difference from uniform selection "
        "(pp, descriptive) and wins/losses over the 98 instances.", "tab:s26a", r"Arm & X (\%) & Synthetic (\%) & All (\%) & $\Delta$ vs.\ uniform & W/L", lin, "lccccc"))
    rot = [("H181", "Primary", "RP $-$ U, 98 instances"), ("H182", "Primary", "RP $-$ S65, 98 instances"), ("H183", "Primary", "HG-UCB $-$ U, 98 instances"), ("H184", "Secondary", "RP $-$ U, instances X"),
           ("H185", "Secondary", "RP $-$ U, synthetic"), ("H186", "Secondary", "Scaled removal $-$ U, 98 instances"), ("H187", "Secondary", "Spearman correlation of RP $-$ U with the number of routes"),
           ("H188", "Secondary", "Partial correlation of RP $-$ U with the number of routes given the size")]
    lin = []
    for cid, g, nome in rot:
        r = aa[aa.id.str.startswith(cid + " ")].iloc[0]
        if cid in ("H187", "H188"):
            lin.append(" & ".join([g, nome, f"$\\rho={gt.sgn(r.dif_pp)}$", gt.padj(r.p_holm), "---", "---"]))
        else:
            lin.append(" & ".join([g, nome, f"{gt.sgn(r.dif_pp)} [{gt.sgn(r.ic_lo)}, {gt.sgn(r.ic_hi)}]", gt.padj(r.p_holm), f"{int(r.vit_a)}/{int(r.der_a)}", f"{r.mde_pp:.2f}"]))
    gt.escreve("tab_s26f.tex", gt.tabela(
        "Study 26: confirmatory tests (mean paired difference in pp [95\\% CI]; Holm-adjusted $p$ over three for the primary and five for the secondary family; wins/losses of the first-named arm; MDE: "
        "minimum detectable effect at 80\\% power).", "tab:s26f", r"Test & Contrast & $\Delta$ [CI] & $p$ & W/L & MDE", lin, "llcccc"))


# ------------------------------------------------------------------------------------------------ Estudo 27
def estudo27():
    if not (RES / "analise_etapa27.csv").exists():
        print("estudo27: sem analise_etapa27.csv, nada gerado")
        return
    aa = pd.read_csv(RES / "analise_etapa27.csv")
    macros_linhas("s27", aa)
    flags_hipoteses("s27", RES / "analise_etapa27_hipoteses.csv", 189)
    NUM["s27_nruns"] = milhar(len(pd.read_csv(RES / "etapa27_eval.csv")))
    NUM["s27_nlay"] = str(int(aa[aa.id.str.startswith("H189 ")].iloc[0].n_inst))
    neg = lambda x: f"{x:+.2f}".replace("-", "$-$")  # noqa: E731
    lin = []
    red = json.loads((RES / "analise_revisao_externa.json").read_text())["reducao27"]   # mediana por instancia, como nos Estudos 21, 25 e 26 (Entrada 190)
    for _, r in pd.read_csv(RES / "analise_etapa27_resumo.csv").iterrows():
        k = int(r.r)
        NUM[f"s27_K_{k}"], NUM[f"s27_gap_{k}"], NUM[f"s27_dif_{k}"] = f"{r.K:.0f}", f"{r.gap_U:.2f}", gt.sgn(r.dif)
        NUM[f"s27_rel_{k}"], NUM[f"s27_it_{k}"], NUM[f"s27_usorp_{k}"] = f"{-100 * red[str(k)]['mediana']:.0f}", f"{r.razao_it:.2f}", f"{r.uso_rota_pequena:.0f}"
        lin.append(" & ".join([f"{k}", f"{r.K:.0f}", f"{r.gap_U:.2f}", gt.sgn(r.dif), f"{-100 * red[str(k)]['mediana']:.0f}\\%".replace("-", "$-$"), f"{r.razao_it:.2f}"]))
    gt.escreve("tab_s27a.tex", gt.tabela(
        "Study 27: effect of the mean route size at fixed layout and demands (\\num{s27_nlay} layouts): mean number of routes of the reference solution, mean gap of uniform selection (\\%), difference of "
        "the adaptive weights from uniform selection (pp), relative reduction of the gap (median over the layouts) and ratio of iterations.", "tab:s27a", r"Route size & Routes & Gap U (\%) & RP $-$ U & Reduction & Iterations RP/U", lin, "cccccc"))
    tr = pd.read_csv(RES / "analise_etapa27_tendencia.csv").iloc[0]
    NUM["s27_trend_rho"], NUM["s27_trend_p"] = neg(tr.rho_medio), gt.padj(tr.p_wilcoxon)
    rot = [("H189", "Primary", "RP $-$ U at $r=4$ minus at $r=25$"), ("H190", "Primary", "RP $-$ U at $r=4$"), ("H191", "Secondary", "RP $-$ U at $r=4$ minus at $r=10$"), ("H192", "Secondary", "RP $-$ U at $r=10$ minus at $r=25$")]
    lin = []
    for cid, g, nome in rot:
        r = aa[aa.id.str.startswith(cid + " ")].iloc[0]
        lin.append(" & ".join([g, nome, f"{gt.sgn(r.dif_pp)} [{gt.sgn(r.ic_lo)}, {gt.sgn(r.ic_hi)}]", gt.padj(r.p_holm), f"{int(r.vit_a)}/{int(r.der_a)}", f"{r.mde_pp:.2f}"]))
    gt.escreve("tab_s27f.tex", gt.tabela(
        "Study 27: confirmatory contrasts (mean paired difference in pp [95\\% CI] over the layouts; Holm-adjusted $p$ over two for each family; wins/losses; MDE: minimum detectable effect at 80\\% power).",
        "tab:s27f", r"Test & Contrast & $\Delta$ [CI] & $p$ & W/L & MDE", lin, "llcccc"))


# ------------------------------------------------------------------------------------------------ Estudo 28
def estudo28():
    if not (RES / "analise_etapa28.csv").exists():
        print("estudo28: sem analise_etapa28.csv, nada gerado")
        return
    import analisar_etapa28 as a28
    d = pd.concat([a28.ler28(), a28.referencia_p7()], ignore_index=True)
    if "S65@P21" not in set(d.braco):
        d = pd.concat([d, d[d.braco == "S33@P21"].assign(braco="S65@P21")], ignore_index=True)
    t = piv(d)
    NUM["s28_nruns"] = milhar(len(pd.read_csv(RES / "etapa28_eval.csv")))
    NUM["s28_n_inst"] = str(len(t))
    for a in t.columns:
        arm, pool = a.split("@")
        NUM[f"s28_gap_{pool}_{arm}"], NUM[f"s28_g2_{pool}_{arm}"] = f"{t[a].mean():.3f}", gt.f2(t[a].mean())
    aa = pd.read_csv(RES / "analise_etapa28.csv")
    macros_linhas("s28", aa)
    flags_hipoteses("s28", RES / "analise_etapa28_hipoteses.csv", 193)
    neg = lambda x: f"{x:+.2f}".replace("-", "$-$")  # noqa: E731
    r198 = aa[aa.id.str.startswith("H198 ")].iloc[0]
    NUM["s28_rho_K"], NUM["s28_n_RC"] = neg(r198.dif_pp), str(int(r198.n_inst))
    for _, r in pd.read_csv(RES / "analise_etapa28_classes.csv").iterrows():
        c = r.classe
        NUM[f"s28_cl_K_{c}"], NUM[f"s28_cl_gapU_{c}"] = f"{r.K:.0f}", f"{r.gap_U:.2f}"
        for col in ("RP_U", "S33_U", "HG_U", "RP_S33"):
            NUM[f"s28_cl_{col}_{c}"] = gt.sgn(r[col])
        NUM[f"s28_cl_it_{c}"] = f"{r.razao_it:.2f}"
    for _, r in pd.read_csv(RES / "analise_etapa28_uso.csv").iterrows():
        NUM[f"s28_it_{r.braco}"] = milhar(int(round(r.iteracoes)))
    uso28 = pd.read_csv(RES / "analise_etapa28_uso.csv").set_index("braco")
    vet28 = lambda x: [float(v) for v in x.split("|")]  # noqa: E731
    dd, rr = vet28(uso28.loc["RP", "uso_d"]), vet28(uso28.loc["RP", "uso_r"])
    NUM["s28_rp_d_lo"], NUM["s28_rp_d_hi"] = f"{min(dd):.3f}", f"{max(dd):.3f}"
    NUM["s28_rp_r_lo"], NUM["s28_rp_r_hi"] = f"{min(rr):.3f}", f"{max(rr):.3f}"
    sd, sr = vet28(uso28.loc["S33", "uso_d"]), vet28(uso28.loc["S33", "uso_r"])
    NUM["s28_s33_d_min1"], NUM["s28_s33_d_min2"] = f"{sorted(sd)[0]:.3f}", f"{sorted(sd)[1]:.3f}"
    NUM["s28_s33_r_max"] = f"{max(sr):.2f}"
    NUM["s28_it_ratio_RP"] = f"{uso28.loc['RP', 'iteracoes'] / uso28.loc['U', 'iteracoes']:.2f}"
    f_esc = RES / "etapa28_ajuste_escolhidas.json"
    if f_esc.exists():
        esc = json.loads(f_esc.read_text())
        NUM["s28_es_gap33"], NUM["s28_es_gap65"] = f"{esc['S33']['gap_ajuste']:.3f}", f"{esc['S65']['gap_ajuste']:.3f}"
        NUM["s28_es_changed65"] = "yes" if esc["S65"]["mudou"] else "no"
        tr = {x["geracao"]: x for x in esc["trajetoria"]}
        NUM["s28_es_gap0"] = f"{tr[0]['gap_ajuste']:.3f}"
    f_val = RES / "etapa28_validacao.csv"
    if f_val.exists():
        v = pd.read_csv(f_val)
        for arm, g in v[v.viavel].groupby("braco").gap_pct.mean().items():
            NUM[f"s28_val_{arm[len('s28_'):]}"] = f"{g:.3f}"
    nomes = [("U", "Uniform selection"), ("RP", "Adaptive weights"), ("S33", "Static mixture, 33 evaluations"), ("S65", "Static mixture, 65 evaluations"), ("HG", "HG-UCB")]
    lin = []
    for a, nome in nomes:
        c21, c7 = f"{a}@P21", f"{a}@P7"
        lin.append(" & ".join([nome, f"{t[c7].mean():.2f}" if c7 in t.columns else "---", f"{t[c21].mean():.2f}", "---" if a == "U" else gt.sgn((t[c21] - t["U@P21"]).mean()),
                               "---" if a == "U" else f"{int(((t[c21] - t['U@P21']) < -1e-9).sum())}/{int(((t[c21] - t['U@P21']) > 1e-9).sum())}"]))
    gt.escreve("tab_s28a.tex", gt.tabela(
        "Study 28: mean gap (\\%) on the 56 Solomon instances in the ALNS of the CVRPTW with 7 operators (Study 16, the same five seeds) and with 21; difference from uniform selection in the pool of 21 "
        "(pp, descriptive) and wins/losses.", "tab:s28a", r"Arm & 7 operators (\%) & 21 operators (\%) & $\Delta$ vs.\ uniform (21) & W/L", lin, "lcccc"))
    rot = [("H193", "Primary", "RP $-$ S33, pool of 21"), ("H194", "Primary", "Difference of (RP $-$ S33) between the pools of 21 and 7"), ("H195", "Primary", "RP $-$ U, pool of 21"),
           ("H196", "Secondary", "RP $-$ S65, pool of 21"), ("H197", "Secondary", "HG-UCB $-$ U, pool of 21"), ("H198", "Secondary", "Spearman correlation of RP $-$ U with the number of routes (classes R and RC)")]
    lin = []
    for cid, g, nome in rot:
        r = aa[aa.id.str.startswith(cid + " ")].iloc[0]
        if cid == "H198":
            lin.append(" & ".join([g, nome, f"$\\rho={gt.sgn(r.dif_pp)}$", gt.padj(r.p_holm), "---", "---"]))
        else:
            lin.append(" & ".join([g, nome, f"{gt.sgn(r.dif_pp)} [{gt.sgn(r.ic_lo)}, {gt.sgn(r.ic_hi)}]", gt.padj(r.p_holm), f"{int(r.vit_a)}/{int(r.der_a)}", f"{r.mde_pp:.2f}"]))
    gt.escreve("tab_s28f.tex", gt.tabela(
        "Study 28: confirmatory tests (mean paired difference in pp [95\\% CI]; Holm-adjusted $p$ over three for each family; wins/losses of the first-named arm; MDE: minimum detectable effect at 80\\% power).",
        "tab:s28f", r"Test & Contrast & $\Delta$ [CI] & $p$ & W/L & MDE", lin, "llcccc"))


def estudo29():
    if not (RES / "analise_etapa29.csv").exists():
        print("estudo29: sem analise_etapa29.csv, nada gerado")
        return
    import analisar_etapa29 as a29
    esc = json.loads((RES / "etapa29_ajuste_escolhidas.json").read_text())
    d = a29.ler29(esc)
    t = piv(d)
    f_ev = RES / "etapa29_eval.csv"
    NUM["s29_nruns"] = milhar(len(pd.read_csv(f_ev))) if f_ev.exists() else "0"
    NUM["s29_n_inst"] = str(len(t))
    for a in t.columns:
        arm, pool = a.split("@")
        NUM[f"s29_gap_{pool}_{arm}"], NUM[f"s29_g2_{pool}_{arm}"] = f"{t[a].mean():.3f}", gt.f2(t[a].mean())
    aa = pd.read_csv(RES / "analise_etapa29.csv")
    macros_linhas("s29", aa)
    flags_hipoteses("s29", RES / "analise_etapa29_hipoteses.csv", 199)
    for fam in ("RP", "HG"):
        e = esc[fam]
        NUM[f"s29_{fam}_mudou"] = "yes" if e["mudou"] else "no"
        NUM[f"s29_{fam}_gap_pad"], NUM[f"s29_{fam}_gap_esc"] = f"{e['gap_padrao']:.3f}", f"{e['gap_ajuste']:.3f}"
        NUM[f"s29_{fam}_cfg"] = e["config_id"]
        for k, v in e["params"].items():
            NUM[f"s29_{fam}_{k}"] = f"{v:g}"
    for _, r in pd.read_csv(RES / "analise_etapa29_dispersao_ajuste.csv").iterrows():
        for col, nome in (("padrao", "pad"), ("minimo", "min"), ("mediana", "med"), ("maximo", "max"), ("dp", "dp")):
            NUM[f"s29_disp_{r.metodo}_{nome}"] = f"{r[col]:.3f}"
    for _, r in pd.read_csv(RES / "analise_etapa29_validacao.csv").iterrows():
        NUM[f"s29_val_{r.braco}"] = f"{r.gap_validacao:.3f}"
    for _, r in pd.read_csv(RES / "analise_etapa29_classes.csv").iterrows():
        c = r.classe
        NUM[f"s29_cl_gapU_{c}"] = f"{r.gap_U:.2f}"
        for col in ("RPt_U", "HGt_U", "S33_U", "RPt_S33", "HGt_S33"):
            NUM[f"s29_cl_{col}_{c}"] = gt.sgn(r[col])
    uso = pd.read_csv(RES / "analise_etapa29_uso.csv").set_index("braco")
    for b in uso.index:
        NUM[f"s29_it_{b}"] = milhar(int(round(uso.loc[b, "iteracoes"])))
        NUM[f"s29_ent_d_{b}"], NUM[f"s29_ent_r_{b}"] = f"{uso.loc[b, 'entropia_d']:.3f}", f"{uso.loc[b, 'entropia_r']:.3f}"
    for b in ("RPt", "HGt", "RP", "S33"):
        NUM[f"s29_it_ratio_{b}"] = f"{uso.loc[b, 'iteracoes'] / uso.loc['U', 'iteracoes']:.2f}"
    nomes = [("U", "Uniform selection"), ("RP", "Adaptive weights, default"), ("RPt", "Adaptive weights, tuned"), ("HG", "HG-UCB, configured for seven operators"), ("HGt", "HG-UCB, tuned"),
             ("S33", "Static mixture, 33 evaluations"), ("S65", "Static mixture, 65 evaluations")]
    lin = []
    for a, nome in nomes:
        c = f"{a}@P21"
        if c not in t.columns:
            continue
        dU, dS = t[c] - t["U@P21"], t[c] - t["S33@P21"]
        lin.append(" & ".join([nome, f"{t[c].mean():.2f}", "---" if a == "U" else gt.sgn(dU.mean()), "---" if a == "U" else f"{int((dU < -1e-9).sum())}/{int((dU > 1e-9).sum())}",
                               "---" if a == "S33" else gt.sgn(dS.mean())]))
    gt.escreve("tab_s29a.tex", gt.tabela(
        "Study 29: mean gap (\\%) on the 56 Solomon instances in the pool of 21 operators of the ALNS of the CVRPTW; difference from uniform selection (pp, descriptive) with wins/losses, and difference from the "
        "mixture tuned with 33 evaluations. The adaptive weights and HG-UCB tuned with the same effort as the mixture are marked 'tuned'.", "tab:s29a",
        r"Arm & Gap (\%) & $\Delta$ vs.\ uniform & W/L & $\Delta$ vs.\ S33", lin, "lcccc"))
    rot = [("H199", "Primary", "RPt $-$ S33"), ("H200", "Primary", "RPt $-$ U"), ("H201", "Primary", "RPt $-$ RP"),
           ("H202", "Secondary", "HGt $-$ U"), ("H203", "Secondary", "HGt $-$ S33"), ("H204", "Secondary", "HGt $-$ HG")]
    lin = []
    for cid, g, nome in rot:
        r = aa[aa.id.str.startswith(cid + " ")].iloc[0]
        lin.append(" & ".join([g, nome, f"{gt.sgn(r.dif_pp)} [{gt.sgn(r.ic_lo)}, {gt.sgn(r.ic_hi)}]", gt.padj(r.p_holm), f"{int(r.vit_a)}/{int(r.der_a)}", f"{r.mde_pp:.2f}"]))
    gt.escreve("tab_s29f.tex", gt.tabela(
        "Study 29: confirmatory tests (mean paired difference in pp [95\\% CI]; Holm-adjusted $p$ over three for each family; wins/losses of the first-named arm; MDE: minimum detectable effect at 80\\% power).",
        "tab:s29f", r"Test & Contrast & $\Delta$ [CI] & $p$ & W/L & MDE", lin, "llcccc"))


def estudo30():
    if not (RES / "analise_etapa30.csv").exists():
        print("estudo30: sem analise_etapa30.csv, nada gerado")
        return
    import analisar_etapa30 as a30
    esc = json.loads((RES / "etapa30_selecao.json").read_text())
    d = a30.ler30(esc)
    t = piv(d)
    NUM["s30_nruns"] = milhar(len(pd.read_csv(RES / "etapa30_eval.csv")))
    NUM["s30_n_inst"] = str(len(t))
    NUM["s30_cstar"] = f"{esc['c_estrela']:g}"
    NUM["s30_cstar_uq"] = f"{esc['c_estrela_Uq_estudo23']:g}"
    for c, g in esc["gap_ajuste_RPq"].items():
        NUM[f"s30_cal_{c.replace('.', 'p')}"] = f"{g:.3f}"
    gs = sorted(esc["gap_ajuste_RPq"].values())
    NUM["s30_cal_margem"] = f"{gs[1] - gs[0]:.2f}"                     # margem do vencedor da calibracao sobre o segundo
    for a in t.columns:
        NUM[f"s30_gap_{a}"], NUM[f"s30_g2_{a}"] = f"{t[a].mean():.3f}", gt.f2(t[a].mean())
    aa = pd.read_csv(RES / "analise_etapa30.csv")
    macros_linhas("s30", aa)
    for k in [k for k, v in NUM.items() if k.startswith("s30") and "nan" in str(v)]:   # a correlacao (H209) nao tem IC95%: sem macro de IC
        del NUM[k]
    NUM["s30_rho_H209"] = f"{aa[aa.id.str.startswith('H209 ')].iloc[0].dif_pp:+.2f}"     # para usar dentro de $...$
    flags_hipoteses("s30", RES / "analise_etapa30_hipoteses.csv", 205)
    rz = pd.read_csv(RES / "analise_etapa30_razoes.csv")
    for i, r in rz.iterrows():
        NUM[f"s30_razao{i}"], NUM[f"s30_razao{i}_lo"], NUM[f"s30_razao{i}_hi"] = f"{r.estimativa:.2f}", f"{r.ic_lo:.2f}", f"{r.ic_hi:.2f}"
    uso = pd.read_csv(RES / "analise_etapa30_uso.csv").set_index("braco")
    for b in uso.index:
        NUM[f"s30_it_{b}"] = milhar(int(round(uso.loc[b, "iteracoes"])))
    for b in ("Uq", "RP", "RPq", "SRPq"):
        NUM[f"s30_it_ratio_{b}"] = f"{uso.loc[b, 'iteracoes'] / uso.loc['U', 'iteracoes']:.2f}"
    f_val = RES / "etapa30_validacao.csv"
    if f_val.exists():
        v = pd.read_csv(f_val)
        NUM["s30_val_RPq"] = f"{v[v.viavel].gap_pct.mean():.3f}"
    nomes = [("U", "Uniform selection"), ("Uq", "Uniform, removal size scaled"), ("RP", "Adaptive weights"), ("RPq", "Adaptive weights, removal size scaled"), ("SRPq", "Static replay of RPq usage"),
             ("S65", "Static mixture, 65 evaluations"), ("HG", "HG-UCB")]
    lin = []
    for a, nome in nomes:
        if a not in t.columns or (a == "RPq" and esc["c_estrela"] == 1.0):   # com c* = 1 a coluna RPq e copia de RP: uma linha so
            continue
        dU, dQ = t[a] - t["U"], t[a] - t["Uq"]
        lin.append(" & ".join([nome, f"{t[a].mean():.2f}", "---" if a == "U" else gt.sgn(dU.mean()), "---" if a == "U" else f"{int((dU < -1e-9).sum())}/{int((dU > 1e-9).sum())}",
                               "---" if a == "Uq" else gt.sgn(dQ.mean())]))
    nota_c = ("The removal-size scale that won the calibration of the adaptive weights is " + f"{esc['c_estrela']:g}" + " (the default), so the calibrated weights (RPq) are the default weights (RP) and the two arms are one row. "
              if esc["c_estrela"] == 1.0 else "")
    gt.escreve("tab_s30a.tex", gt.tabela(
        "Study 30: mean gap (\\%) on the 98 new instances in the pool of 21 operators of the ALNS of the CVRP; difference from uniform selection (pp, descriptive) with wins/losses, and difference from uniform "
        "selection with the removal size scaled (Uq). " + nota_c.strip(), "tab:s30a", r"Arm & Gap (\%) & $\Delta$ vs.\ uniform & W/L & $\Delta$ vs.\ Uq", lin, "lcccc"))
    rot = [("H205", "RPq $-$ Uq"), ("H206", "RPq $-$ RP"), ("H207", "RPq $-$ SRPq"), ("H208", "SRPq $-$ Uq"), ("H209", "Spearman correlation of RPq $-$ Uq with the number of routes")]
    lin = []
    for cid, nome in rot:
        r = aa[aa.id.str.startswith(cid + " ")].iloc[0]
        if cid == "H209":
            lin.append(" & ".join([cid, nome, f"$\\rho={r.dif_pp:+.2f}$", gt.padj(r.p_holm), "---", "---"]))
        elif cid == "H206" and esc["c_estrela"] == 1.0:
            lin.append(" & ".join([cid, nome, "0 (same arm)", "---", "---", "---"]))
        else:
            lin.append(" & ".join([cid, nome, f"{gt.sgn(r.dif_pp)} [{gt.sgn(r.ic_lo)}, {gt.sgn(r.ic_hi)}]", gt.padj(r.p_holm), f"{int(r.vit_a)}/{int(r.der_a)}", f"{r.mde_pp:.2f}"]))
    gt.escreve("tab_s30f.tex", gt.tabela(
        "Study 30: confirmatory tests (mean paired difference in pp [95\\% CI]; Holm-adjusted $p$ over three (H205 to H207) or two (H208, H209); wins/losses of the first-named arm; MDE: minimum detectable effect "
        "at 80\\% power). " + nota_c.strip(), "tab:s30f", r"Hyp. & Contrast & $\Delta$ [CI] & $p$ & W/L & MDE", lin, "llcccc"))
    f_x = RES / "analise_etapa30_expl.csv"
    if f_x.exists():
        # exploratorio pos hoc (Entrada 162): moderacao pelo numero de rotas K dos ganhos de cada braco
        for _, r in pd.read_csv(f_x).iterrows():
            k = r.contraste.replace(" - ", "_")
            NUM[f"s30_rhoK_{k}"], NUM[f"s30_pK_{k}"] = gt.sgn(r.rho_K), gt.padj(r.p_K)
            NUM[f"s30_rhoKn_{k}"], NUM[f"s30_pKn_{k}"] = gt.sgn(r.rho_K_dado_n), gt.padj(r.p_K_dado_n)
    f_sel = RES / "etapa30_srpq_pesos.json"
    if f_sel.exists():
        w = json.loads(f_sel.read_text())
        NUM["s30_w_d_max"], NUM["s30_w_d_min"] = f"{max(w['pesos_d']):.3f}", f"{min(w['pesos_d']):.3f}"
    uso_rp = uso.loc["RP", "uso_d"].split("|") if "uso_d" in uso.columns else []
    if uso_rp:
        NUM["s30_rp_d_max"] = f"{max(float(x) for x in uso_rp):.3f}"


def estudo31():
    if not (RES / "analise_etapa31.csv").exists():
        print("estudo31: sem analise_etapa31.csv, nada gerado")
        return
    import analisar_etapa31 as a31
    t = piv(a31.ler31())
    NUM["s31_nruns"] = milhar(len(pd.read_csv(RES / "etapa31_eval.csv")))
    NUM["s31_nruns_tune"] = milhar(len(pd.read_csv(RES / "etapa31_ajuste_static.csv")))
    NUM["s31_n_inst"] = str(len(t))
    for a in t.columns:
        arm, pool = a.split("@")
        NUM[f"s31_gap_{pool}_{arm}"], NUM[f"s31_g2_{pool}_{arm}"] = f"{t[a].mean():.3f}", gt.f2(t[a].mean())
    aa = pd.read_csv(RES / "analise_etapa31.csv")
    macros_linhas("s31", aa)
    flags_hipoteses("s31", RES / "analise_etapa31_hipoteses.csv", 210)
    tr = json.loads((RES / "etapa31_selecao.json").read_text())["trajetoria"]
    NUM["s31_es_gap0"], NUM["s31_es_gap_fim"] = f"{tr[0]['gap_ajuste']:.3f}", f"{tr[-1]['gap_ajuste']:.3f}"
    uso = pd.read_csv(RES / "analise_etapa31_uso.csv").set_index("braco")
    for b in uso.index:
        arm = b.split("@")[0]
        NUM[f"s31_it_{arm}"] = milhar(int(round(uso.loc[b, "iteracoes"])))
        for i, x in enumerate(str(uso.loc[b, "classe_d"]).split("|")):
            NUM[f"s31_cd{i + 1}_{arm}"] = x
        for i, x in enumerate(str(uso.loc[b, "classe_r"]).split("|")):
            NUM[f"s31_cr{i + 1}_{arm}"] = x
        NUM[f"s31_copia_max_{arm}"], NUM[f"s31_copia_min_{arm}"] = f"{uso.loc[b, 'copia_d_max']:.3f}", f"{uso.loc[b, 'copia_d_min']:.3f}"
    for arm in ("RP", "S33"):
        NUM[f"s31_it_ratio_{arm}"] = f"{uso.loc[arm + '@C', 'iteracoes'] / uso.loc['U@C', 'iteracoes']:.2f}"
    NUM["s31_frac_folga"] = f"{(t['S33@C'] - t['U@C']).mean() / (t['S33@P7'] - t['U@P7']).mean():.2f}"
    # decomposicao aproximada (Entrada 163): RP - S33 em P7, com as copias e com 21 operadores distintos (Estudo 21, as mesmas 51 instancias)
    t21 = piv(dados21())
    d7, dC, dD = (t["RP@P7"] - t["S33@P7"]).mean(), (t["RP@C"] - t["S33@C"]).mean(), (t21["RP@P21"] - t21["S33@P21"]).mean()
    NUM["s31_dif_P7"], NUM["s31_dif_C"], NUM["s31_dif_P21"] = gt.sgn(d7), gt.sgn(dC), gt.sgn(dD)
    NUM["s31_dec_clone"], NUM["s31_dec_dist"], NUM["s31_dec_frac"] = f"{d7 - dC:.2f}", f"{d7 - dD:.2f}", f"{(d7 - dC) / (d7 - dD):.2f}"
    NUM["s31_n_inst_21"] = str(len(t21))
    get = lambda s: aa[aa.id.str.replace(r"^H\d+ ", "", regex=True) == s].iloc[0]  # noqa: E731
    ci = lambda r: f"{gt.sgn(r.dif_pp)} [{gt.sgn(r.ic_lo)}, {gt.sgn(r.ic_hi)}]"  # noqa: E731
    lin = []
    for arm, nome, cid in (("U", "Uniform selection (control)", "U@C-U@P7"), ("RP", "Adaptive weights", "RP@C-RP@P7"), ("S33", "Static mixture, 33 evaluations", "S33@C-S33@P7")):
        r = get(cid)
        lin.append(" & ".join([nome, f"{t[arm + '@P7'].mean():.2f}", f"{t[arm + '@C'].mean():.2f}", ci(r), f"{int(r.vit_a)}/{int(r.der_a)}"]))
    gt.escreve("tab_s31a.tex", gt.tabela(
        "Study 31: mean gap (\\%) on the 51 instances with the seven operators of Studies 9 and 12 and with every operator tripled (21 operators of equal quality), and the difference (cloned minus seven, pp [95\\% CI]) "
        "with wins/losses of the cloned pool.", "tab:s31a", r"Arm & 7 operators (\%) & 21 clones (\%) & $\Delta$ clones $-$ 7 operators [CI] & W/L", lin, "lcccc"))
    rot = [("H210", "S33 clones $-$ S33 seven", True), ("H211", "RP clones $-$ RP seven", True), ("H212", "S33 clones $-$ U clones", False), ("H213", "RP clones $-$ S33 clones", True)]
    lin = []
    for cid, nome, eq in rot:
        r = aa[aa.id.str.startswith(cid + " ")].iloc[0]
        lin.append(" & ".join([cid, nome, ci(r), gt.padj(r.p_holm), f"{int(r.vit_a)}/{int(r.der_a)}", f"{r.mde_pp:.2f}", ("yes" if bool(r.equiv_010) else "no") if eq else "---"]))
    gt.escreve("tab_s31f.tex", gt.tabela(
        "Study 31: confirmatory tests (mean paired difference in pp [95\\% CI]; $p$: Wilcoxon test of a difference, Holm-adjusted over four; wins/losses of the first-named arm; MDE: minimum detectable effect at 80\\% power; "
        "Eq.: the 90\\% interval of the mean difference lies within $\\pm0.10$ pp, the criterion of the pre-specified equivalence hypotheses H210, H211 and H213).",
        "tab:s31f", r"Hyp. & Contrast & $\Delta$ [CI] & $p$ & W/L & MDE & Eq.", lin, "llcccc" + "c"))


def estudo32():
    """Estudo 32 (replicas do ajustador da mistura). Entradas 161 (pre-registro) e 165 (resultados); prefixos s32c (CVRP) e s32t (CVRPTW)."""
    if not (RES / "analise_etapa32.csv").exists():
        print("estudo32: sem analise_etapa32.csv, nada gerado")
        return
    aa = pd.read_csv(RES / "analise_etapa32.csv")
    nomes_bloco = {"cvrp": "c", "tw": "t"}
    for bl, sub in aa.groupby("bloco"):
        macros_linhas(f"s32{nomes_bloco[bl]}", sub)
        NUM[f"s32{nomes_bloco[bl]}_n_inst"] = str(int(sub.n_inst.iloc[0]))
    flags_hipoteses("s32", RES / "analise_etapa32_hipoteses.csv", 214)
    ds = pd.read_csv(RES / "analise_etapa32_dispersao.csv").set_index("bloco")
    for bl, k in nomes_bloco.items():
        r = ds.loc[bl]
        NUM[f"s32{k}_disp_dp"], NUM[f"s32{k}_disp_amp"] = f"{r.dp:.2f}", f"{r.amplitude:.2f}"
        for a in ("S33", "S33r1", "S33r2"):
            NUM[f"s32{k}_gap_{a}"] = f"{r['gap_' + a]:.2f}"
    for bl, k in nomes_bloco.items():
        ev = pd.read_csv(RES / f"etapa32_eval_{bl}.csv")
        NUM[f"s32{k}_nruns"] = milhar(len(ev))
        NUM[f"s32{k}_nruns_tune"] = milhar(sum(len(pd.read_csv(RES / f"etapa32_ajuste_{bl}_r{i}.csv")) for i in (1, 2)))
    sel = json.loads((RES / "etapa32_selecao.json").read_text())
    for nome, v in sel.items():
        k = nomes_bloco[nome.split("_")[0]]
        rep = nome.split("_")[1]
        g = v.get("gap_ajuste", v.get("melhor"))
        if g is not None:
            NUM[f"s32{k}_tune_{rep}"] = f"{float(g):.3f}"
        NUM[f"s32{k}_uniforme_{rep}"] = "yes" if max(v["pesos_d"]) - min(v["pesos_d"]) < 1e-3 and max(v["pesos_r"]) - min(v["pesos_r"]) < 1e-3 else "no"
    brier = []
    hy = pd.read_csv(RES / "analise_etapa32_hipoteses.csv")
    for p, ok in zip((0.85, 0.85, 0.70, 0.70), hy.confirmada):
        brier.append((p - float(bool(ok))) ** 2)
    NUM["s32_brier"] = f"{np.mean(brier):.3f}"
    # tabelas
    g = lambda bl, s: aa[(aa.bloco == bl) & (aa.id.str.replace(r"^H\d+ ", "", regex=True) == s)].iloc[0]  # noqa: E731
    ci = lambda r: f"{gt.sgn(r.dif_pp)} [{gt.sgn(r.ic_lo)}, {gt.sgn(r.ic_hi)}]"  # noqa: E731
    lin = []
    for nome, cid in (("Original mixture (Studies 21, 28)", "S33-U@P21"), ("Replica 1", "S33r1-U@P21"), ("Replica 2", "S33r2-U@P21"), ("Adaptive weights", "RP-U@P21")):
        cells = [nome]
        for bl, k in nomes_bloco.items():
            r = g(bl, cid)
            arm = cid.split("-")[0]
            gap = ds.loc[bl, "gap_" + arm] if arm.startswith("S33") else None
            cells += [f"{gap:.2f}" if gap is not None else "---", ci(r)]
        lin.append(" & ".join(cells))
    gt.escreve("tab_s32a.tex", gt.tabela(
        "Study 32: the original tuned mixture and two replicas of its whole tuning run (new seeds), and the adaptive weights, in the pools of 21 operators of the ALNS of the CVRP (51 instances of Study 21) and of the "
        "CVRPTW (56 Solomon instances of Study 28): mean gap of each mixture (\\%) and mean paired difference from uniform selection (pp [95\\% CI]). In the CVRP the second replica kept the uniform starting mixture.",
        "tab:s32a", r"Arm & CVRP gap (\%) & CVRP $-$ uniform [CI] & CVRPTW gap (\%) & CVRPTW $-$ uniform [CI]", lin, "lcccc"))
    lin = []
    for cid, bl, nome in (("H214", "cvrp", "CVRP: RP $-$ replica 1"), ("H215", "cvrp", "CVRP: RP $-$ replica 2"), ("H216", "tw", "CVRPTW: replica 1 $-$ RP"), ("H217", "tw", "CVRPTW: replica 2 $-$ RP")):
        r = aa[aa.id.str.startswith(cid + " ")].iloc[0]
        lin.append(" & ".join([cid, nome, ci(r), gt.padj(r.p_holm), f"{int(r.vit_a)}/{int(r.der_a)}", f"{r.mde_pp:.2f}"]))
    for cid, bl, nome in (("S33r1-S33@P21", "cvrp", "CVRP: replica 1 $-$ original (expl.)"), ("S33r2-S33@P21", "cvrp", "CVRP: replica 2 $-$ original (expl.)"),
                          ("S33r1-S33@P21", "tw", "CVRPTW: replica 1 $-$ original (expl.)"), ("S33r2-S33@P21", "tw", "CVRPTW: replica 2 $-$ original (expl.)")):
        r = g(bl, cid)
        lin.append(" & ".join(["---", nome, ci(r), gt.padj(r.p_holm), f"{int(r.vit_a)}/{int(r.der_a)}", f"{r.mde_pp:.2f}"]))
    gt.escreve("tab_s32f.tex", gt.tabela(
        "Study 32: confirmatory tests (Holm over two within each problem) and the exploratory contrasts of each replica with the original mixture (unadjusted $p$); mean paired difference in pp [95\\% CI], wins/losses "
        "of the first-named arm, minimum detectable effect at 80\\% power.", "tab:s32f", r"Hyp. & Contrast & $\Delta$ [CI] & $p$ & W/L & MDE", lin, "llcccc"))


def estudo33():
    """Estudo 33 (escada de contrafactuais e o metodo 'sonda e compromisso'). Entradas 167 (pre-registro) e 168 (resultados); prefixo s33."""
    if not (RES / "analise_etapa33.csv").exists():
        print("estudo33: sem analise_etapa33.csv, nada gerado")
        return
    aa = pd.read_csv(RES / "analise_etapa33.csv")
    macros_linhas("s33", aa)
    flags_hipoteses("s33", RES / "analise_etapa33_hipoteses.csv", 218)
    NUM["s33_n_inst"] = str(int(aa.n_inst.iloc[0]))
    es = pd.read_csv(RES / "analise_etapa33_escada.csv")
    for k, (_, r) in zip(("A", "I", "T", "F", "PTC"), es.iterrows()):
        NUM[f"s33_esc_{k}"], NUM[f"s33_esc_{k}_lo"], NUM[f"s33_esc_{k}_hi"] = gt.sgn(r.estimativa), gt.sgn(r.ic_lo), gt.sgn(r.ic_hi)
        NUM[f"s33_esc_{k}_u"] = gt.f2(r.estimativa)   # parcela sem sinal, para uso em prosa
    ex = pd.read_csv(RES / "analise_etapa33_extra.csv").iloc[0]
    NUM["s33_dist"], NUM["s33_rho_dist"], NUM["s33_p_dist"] = f"{ex.dist_media:.2f}", gt.sgn(ex.rho_dist_ganho), f"{ex.p_dist_ganho:.2f}"
    NUM["s33_rho_distK"], NUM["s33_p_distK"] = gt.sgn(ex.rho_dist_K), f"{ex.p_dist_K:.2f}"
    NUM["s33_brier"] = f"{ex.brier:.3f}"
    sel = json.loads((RES / "etapa33_selecao.json").read_text())
    NUM["s33_f"] = f"{sel['f_estrela']:.2f}"
    for f, g in sel["gap_ajuste"].items():
        NUM[f"s33_cal_{f.replace('.', '')}"] = f"{g:.3f}"
    ev = pd.read_csv(RES / "etapa33_eval.csv")
    NUM["s33_nruns"] = milhar(len(ev))
    NUM["s33_nruns_rp"] = milhar(len(pd.read_csv(RES / "etapa33_rp_fases.csv")))
    NUM["s33_nruns_cal"] = milhar(len(pd.read_csv(RES / "etapa33_calibracao.csv")))
    # iteracoes medias por braco
    e26 = pd.read_csv(RES / "etapa26_eval.csv")
    e30 = pd.read_csv(RES / "etapa30_eval.csv")
    for b, src in (("U", e26[e26.braco == "s26_U"]), ("RP", e26[e26.braco == "s26_RP"]), ("SRPq", e30[e30.braco == "s30_SRPq"]),
                   ("SRPi", ev[ev.braco == "s33_SRPi"]), ("SRPit", ev[ev.braco == "s33_SRPit"]), ("PTC", ev[ev.braco == "s33_PTC"])):
        NUM[f"s33_it_{b}"] = milhar(int(round(src.iteracoes.mean())))
    pf = pd.read_csv(RES / "analise_etapa33_perfil.csv").set_index("quarto")
    tres, aband = ["d7", "d9", "d11"], ["d4", "d5", "d10"]
    NUM["s33_perf_tres_q1"], NUM["s33_perf_tres_q4"] = f"{100 * pf.loc[1, tres].sum():.0f}", f"{100 * pf.loc[4, tres].sum():.0f}"
    NUM["s33_perf_ab_q1"], NUM["s33_perf_ab_q4"] = f"{100 * pf.loc[1, aband].sum():.0f}", f"{100 * pf.loc[4, aband].sum():.0f}"
    # tabelas
    g = lambda s: aa[aa.id.str.replace(r"^H\d+ ", "", regex=True) == s].iloc[0]  # noqa: E731
    ci = lambda r: f"{gt.sgn(r.dif_pp)} [{gt.sgn(r.ic_lo)}, {gt.sgn(r.ic_hi)}]"  # noqa: E731
    lin = []
    for rot, cid, k in (("A: global allocation (SRPq $-$ U)", "SRPq-U", "A"), ("I: allocation per instance (SRPi $-$ SRPq)", "SRPi-SRPq", "I"),
                        ("T: allocation per quarter (SRPit $-$ SRPi)", "SRPit-SRPi", "T"), ("F: feedback within the run (RP $-$ SRPit)", "RP-SRPit", "F"),
                        ("Sum: RP $-$ U", "RP-U", None), ("Probe-then-commit: PTC $-$ U", "PTC-U", "PTC")):
        r = g(cid)
        frac = "1" if k is None else f"{NUM['s33_esc_' + k]} [{NUM['s33_esc_' + k + '_lo']}, {NUM['s33_esc_' + k + '_hi']}]"
        lin.append(" & ".join([rot, ci(r), frac]))
    gt.escreve("tab_s33a.tex", gt.tabela(
        "Study 33: the counterfactual ladder of the adaptive weights (RP) in the pool of 21 operators of the CVRP, on the 98 instances of Study 26. Each rung is a contrast between arms (pp [95\\% CI]); the last "
        "column is its share of the gain of the weights over uniform selection (ratio of means [95\\% bootstrap CI], exploratory). SRPi and SRPit are open-loop replays of the allocation of the weights in the other "
        "seed of the same instance (overall and per quarter of the budget); PTC learns with the weights for the first half of the budget and then freezes them.",
        "tab:s33a", r"Rung & $\Delta$ [CI] & Share of RP $-$ U", lin, "lcc"))
    lin = []
    for h, nome in (("H218", "SRPi $-$ SRPq"), ("H219", "SRPit $-$ SRPi"), ("H220", "RP $-$ SRPit"), ("H221", "PTC $-$ U"), ("H222", "SRPit $-$ U"), ("H223", "PTC $-$ RP (equivalence)")):
        r = aa[aa.id.str.startswith(h + " ")].iloc[0]
        lin.append(" & ".join([h, nome, ci(r), gt.padj(r.p_holm), f"{int(r.vit_a)}/{int(r.der_a)}", f"{r.mde_pp:.2f}", "yes" if r.equiv_010 else "no"]))
    gt.escreve("tab_s33f.tex", gt.tabela(
        "Study 33: confirmatory tests (ladder, Holm over three; method, Holm over two; H223 equivalence within $\\pm0.10$~pp by the 90\\% CI); mean paired difference in pp [95\\% CI], wins/losses of the "
        "first-named arm, minimum detectable effect at 80\\% power.", "tab:s33f", r"Hyp. & Contrast & $\Delta$ [CI] & $p$ & W/L & MDE & Eq.", lin, "llccccc"))


def _ber_txt(r):
    """BER formatada com a censura declarada: '>= 1.50' se o braco e melhor que a uniforme no maior nivel, '<= 0.50' se e pior que ela no menor."""
    c = r.censura if isinstance(r.censura, str) else ""
    return {"alto": r"$\geq$", "baixo": r"$\leq$"}.get(c, "") + f"{r.ber:.2f}"


def estudo34(res=None):
    """Estudo 34 (razao de equivalencia em orcamento, BER). Entradas 170 (pre-registro) e 172 (resultados); prefixo s34. `res`: pasta dos arquivos do Estudo 34 (padrao RES; o ensaio usa outra)."""
    res = RES if res is None else Path(res)
    if not (res / "analise_etapa34.csv").exists():
        print("estudo34: sem analise_etapa34.csv, nada gerado")
        return
    aa = pd.read_csv(res / "analise_etapa34.csv")
    macros_linhas("s34", aa[aa.vit_a.notna()])
    flags_hipoteses("s34", res / "analise_etapa34_hipoteses.csv", 224)
    NUM["s34_n_inst"] = str(int(aa.n_inst.iloc[0]))
    ev = pd.read_csv(res / "etapa34_eval.csv")
    NUM["s34_nruns"] = milhar(len(ev))
    NUM["s34_nruns_tot"] = milhar(len(ev) + 98 * 2 * 9)                          # mais o nivel 1 reutilizado (9 bracos x 98 instancias x 2 seeds)
    NUM["s34_ninv"] = str(int((~ev.viavel.astype(bool)).sum()))
    ex = pd.read_csv(res / "analise_etapa34_extra.csv").iloc[0]
    h26 = aa[aa.id.str.startswith("H226 ")].iloc[0]
    NUM["s34_R"], NUM["s34_R_lo"], NUM["s34_R_hi"] = f"{ex.R:.2f}", f"{ex.R_ic_lo:.2f}", f"{ex.R_ic_hi:.2f}"
    NUM["s34_R90_lo"], NUM["s34_R90_hi"] = f"{ex.R_ic90_lo:.2f}", f"{ex.R_ic90_hi:.2f}"
    NUM["s34p_H226"], NUM["s34apr_H226"] = gt.padj(h26.p_holm), f"{h26.p_bruto:.3f}"
    NUM["s34_beri_med"], NUM["s34_beri_q1"], NUM["s34_beri_q3"] = f"{ex.ber_inst_mediana:.2f}", f"{ex.ber_inst_q1:.2f}", f"{ex.ber_inst_q3:.2f}"
    NUM["s34_beri_cens_alto"], NUM["s34_beri_cens_baixo"] = str(int(ex.ber_inst_cens_alto)), str(int(ex.ber_inst_cens_baixo))
    NUM["s34_rho_K"], NUM["s34_p_K"] = gt.sgn(ex.rho_K), gt.padj(ex.p_K)
    NUM["s34_it_Ubstar"], NUM["s34_it_RP1"] = milhar(int(round(ex.it_U_bstar))), milhar(int(round(ex.it_RP1)))
    NUM["s34_it_ratio"] = f"{ex.it_RP1 / ex.it_U_bstar:.2f}"
    NUM["s34_brier"] = f"{ex.brier:.3f}"
    nv = lambda b: f"{b:g}".replace(".", "")  # noqa: E731
    ber = pd.read_csv(res / "analise_etapa34_ber.csv")
    for _, r in ber.iterrows():
        k = f"s34_ber_{r.braco}_{nv(r.nivel)}"
        NUM[k], NUM[k + "_lo"], NUM[k + "_hi"] = _ber_txt(r), f"{r.ic_lo:.2f}", f"{r.ic_hi:.2f}"
        NUM[k + "_lo90"], NUM[k + "_hi90"] = f"{r.ic90_lo:.2f}", f"{r.ic90_hi:.2f}"
        NUM[k + "_cens"] = f"{100 * (r.frac_cens_baixo + r.frac_cens_alto):.1f}"
        NUM[f"s34_gap_{r.braco}_{nv(r.nivel)}"] = f"{r.gap:.3f}"
    porc = pd.read_csv(res / "analise_etapa34_ber_conjunto.csv")
    for _, r in porc.iterrows():
        k = f"s34_ber{'X' if r.conjunto == 'X_FRESH' else 'S'}_{r.braco}_{nv(r.nivel)}"
        NUM[k], NUM[k + "_lo"], NUM[k + "_hi"] = _ber_txt(r), f"{r.ic_lo:.2f}", f"{r.ic_hi:.2f}"
    cu = pd.read_csv(res / "analise_etapa34_curva.csv")
    for _, r in cu.iterrows():
        k = nv(r.nivel)
        NUM[f"s34_gap_U_{k}"], NUM[f"s34_gUiso_{k}"] = f"{r.gap_U:.3f}", f"{r.gap_U_isotonico:.3f}"
        NUM[f"s34_dU_{k}"], NUM[f"s34_dU_{k}_lo"], NUM[f"s34_dU_{k}_hi"] = gt.sgn(r.dif_vs_1), gt.sgn(r.ic_lo), gt.sgn(r.ic_hi)
    NUM["s34_n_iso_viol"] = str(int((cu.gap_U - cu.gap_U_isotonico).abs().gt(1e-12).sum()))   # niveis em que a regressao isotonica mudou a media
    co = pd.read_csv(res / "analise_etapa34_corda.csv")
    for _, r in co.iterrows():
        NUM[f"s34_corda_{nv(r.r)}"], NUM[f"s34_vies_{nv(r.r)}"] = f"{r.ber_corda:.2f}", gt.sgn(r.vies)
    # tabela a: o atlas da BER
    lb = ber.set_index(["braco", "nivel"])
    lc = porc.set_index(["conjunto", "braco", "nivel"])
    nomes = {"Uq": "Uniform, calibrated removal (Uq)", "S65": "Tuned static mixture (S65)", "HG": "HG-UCB", "SRPq": "Static replay, global (SRPq)",
             "SRPi": "Static replay, per instance (SRPi)", "SRPit": "Static replay, per quarter (SRPit)", "PTC": "Probe-then-commit (PTC)", "RP": "Adaptive weights (RP)"}
    lin = []
    for a, b in [(a, 1.0) for a in ("Uq", "S65", "HG", "SRPq", "SRPi", "SRPit", "PTC", "RP")] + [("RP", 0.5), ("RP", 2.0)]:
        r = lb.loc[(a, b)]
        cel = lambda c: _ber_txt(lc.loc[(c, a, b)]) if (c, a, b) in lc.index else "--"  # noqa: E731
        lin.append(" & ".join([nomes[a], f"{b:g}", f"{r.gap:.3f}", f"{_ber_txt(r)} [{r.ic_lo:.2f}, {r.ic_hi:.2f}]", f"{100 * (r.frac_cens_baixo + r.frac_cens_alto):.1f}",
                               cel("X_FRESH"), cel("SYN_REP")]))
        if (a, b) == ("RP", 1.0):
            lin.append(r"\midrule")
    gt.escreve("tab_s34a.tex", gt.tabela(
        "Study 34: budget-equivalence ratio (BER) of each arm of the pool of 21 operators of the CVRP on the 98 instances of Study 26: the multiple of the budget $b_0$ at which uniform selection reaches the "
        "mean gap of the arm at $b_0$ (isotonic curve of uniform selection at 0.5, 1, 1.5, 2 and 3 times the budget, linear in the logarithm of the budget). 95\\% CI by instance bootstrap (10{,}000 "
        "resamples); $\\geq$ marks an arm better than uniform selection at three times the budget (the BER is then a lower bound), $\\leq$ one worse than it at half the budget; Cens.: share of resamples "
        "censored. The last two columns use the curve of each set of instances. Only the three rows of the adaptive weights enter the confirmatory tests (H224 to H226); the other rows are exploratory.",
        "tab:s34a", r"Arm & $b_0$ & Gap (\%) & BER [95\% CI] & Cens. (\%) & New X & Synthetic", lin, "lcccccc"))
    # tabela c: a curva da uniforme e o RP em cada nivel
    ai = aa.set_index("id")
    lin = []
    for _, r in cu.iterrows():
        b = r.nivel
        dif = "0" if b == 1.0 else f"{gt.sgn(r.dif_vs_1)} [{gt.sgn(r.ic_lo)}, {gt.sgn(r.ic_hi)}]"
        cid = f"RP@{b:g}-U@{b:g}"
        if cid in ai.index:
            x = ai.loc[cid]
            rp = f"{lb.loc[('RP', b)].gap:.3f}" if ("RP", b) in lb.index else "--"
            rpu = f"{gt.sgn(x.dif_pp)} [{gt.sgn(x.ic_lo)}, {gt.sgn(x.ic_hi)}]"
        else:
            rp = rpu = "--"
        lin.append(" & ".join([f"{b:g}", f"{r.gap_U:.3f}", f"{r.gap_U_isotonico:.3f}", dif, rp, rpu]))
    gt.escreve("tab_s34c.tex", gt.tabela(
        "Study 34: mean gap (\\%) of uniform selection and of the adaptive weights (RP) at each multiple of the budget on the 98 instances of Study 26 (the budget 1 is that of Study 26, reused); Iso.: "
        "the isotonic (non-increasing) fit used for the BER; differences in pp [95\\% CI].",
        "tab:s34c", r"Budget & Uniform & Iso. & Uniform $-$ uniform at 1 & RP & RP $-$ uniform", lin, "cccccc"))
    # tabela f: os testes confirmatorios
    hy = pd.read_csv(res / "analise_etapa34_hipoteses.csv")
    ok = dict(zip([h.split()[0] for h in hy.hipotese], hy.confirmada))
    r1, r05, r2 = lb.loc[("RP", 1.0)], lb.loc[("RP", 0.5)], lb.loc[("RP", 2.0)]
    aval = lambda x: (not isinstance(x.censura, str) or x.censura == "") and x.frac_cens_baixo + x.frac_cens_alto <= 0.05  # noqa: E731
    ne1 = "" if aval(r1) else " (n.e.)"
    neR = "" if aval(r05) and aval(r2) else " (n.e.)"
    NUM["s34_aval_1"], NUM["s34_aval_R"] = ("yes" if not ne1 else "no"), ("yes" if not neR else "no")
    g = lambda h: aa[aa.id.str.startswith(h + " ")].iloc[0]  # noqa: E731
    ci = lambda r: f"{gt.sgn(r.dif_pp)} [{gt.sgn(r.ic_lo)}, {gt.sgn(r.ic_hi)}]"  # noqa: E731
    lin = [" & ".join(["H224", r"BER$_\mathrm{RP}(1)$ in [1.15, 1.60]", f"{_ber_txt(r1)} [{r1.ic_lo:.2f}, {r1.ic_hi:.2f}]{ne1}", "--", "yes" if ok["H224"] else "no"]),
           " & ".join(["H225", r"$R$ = BER$_\mathrm{RP}(2)$/BER$_\mathrm{RP}(0.5)$, 90\% CI in [0.87, 1.15]", f"{ex.R:.2f} [{ex.R_ic90_lo:.2f}, {ex.R_ic90_hi:.2f}] (90\\%){neR}", "--", "yes" if ok["H225"] else "no"]),
           " & ".join(["H226", r"$R < 1$", f"{ex.R:.2f} [{ex.R_ic_lo:.2f}, {ex.R_ic_hi:.2f}]{neR}", gt.padj(h26.p_holm), "yes" if ok["H226"] else "no"])]
    for h, nome in (("H227", r"RP at 0.5 $-$ uniform at 1 $>0$"), ("H228", r"Curvature $g(0.5) - 2g(1) + g(2) > 0$"), ("H229", r"RP at 2 $-$ uniform at 2 $<0$")):
        r = g(h)
        lin.append(" & ".join([h, nome, ci(r), gt.padj(r.p_holm), "yes" if ok[h] else "no"]))
    gt.escreve("tab_s34f.tex", gt.tabela(
        "Study 34: confirmatory tests (Entry 170 of the log). H224 and H225 are an interval prediction and an equivalence test; H226 to H229 form one Holm family of four. $R$ compares the BER of the "
        "adaptive weights at twice and at half the budget; $g$ is the mean gap of uniform selection. Estimates in pp or as ratios [95\\% CI unless stated]; a BER censored at the edge of the curve, or "
        "with more than 5\\% of censored resamples, makes H224 to H226 not evaluable (n.e.; counted as not confirmed).",
        "tab:s34f", r"Hyp. & Prediction & Estimate [CI] & $p$ & Conf.", lin, "llccc"))


def estudo35(res=None):
    """Estudo 35 (a curva da uniforme estendida a 4 e 6 vezes o orcamento). Entradas 176 (pre-registro) e de resultados; prefixo s35. `res`: pasta dos arquivos do Estudo 35 (padrao RES; o ensaio usa
    outra). A curva tem sete niveis (0,5; 1; 1,5; 2; 3 dos Estudos 26 e 34; 4 e 6 deste estudo)."""
    res = RES if res is None else Path(res)
    if not (res / "analise_etapa35.csv").exists():
        print("estudo35: sem analise_etapa35.csv, nada gerado")
        return
    aa = pd.read_csv(res / "analise_etapa35.csv")
    macros_linhas("s35", aa[aa.vit_a.notna()])
    flags_hipoteses("s35", res / "analise_etapa35_hipoteses.csv", 230)
    NUM["s35_n_inst"] = str(int(aa.n_inst.iloc[0]))
    ev = pd.read_csv(res / "etapa35_eval.csv")
    NUM["s35_nruns"] = milhar(len(ev))
    NUM["s35_nruns_tot"] = milhar(len(ev) + 1176 + 98 * 2 * 9)                   # mais os 1.176 do Estudo 34 e o nivel 1 reutilizado (9 bracos x 98 instancias x 2 seeds)
    NUM["s35_ninv"] = str(int((~ev.viavel.astype(bool)).sum()))
    ex = pd.read_csv(res / "analise_etapa35_extra.csv").iloc[0]
    h31 = aa[aa.id.str.startswith("H231 ")].iloc[0]
    NUM["s35_R"], NUM["s35_R_lo"], NUM["s35_R_hi"] = f"{ex.R:.2f}", f"{ex.R_ic_lo:.2f}", f"{ex.R_ic_hi:.2f}"
    NUM["s35_R90_lo"], NUM["s35_R90_hi"] = f"{ex.R_ic90_lo:.2f}", f"{ex.R_ic90_hi:.2f}"
    NUM["s35p_H231"], NUM["s35apr_H231"] = gt.padj(h31.p_holm), f"{h31.p_bruto:.3f}"
    for b in ("1", "2"):
        NUM[f"s35_beri{b}_med"], NUM[f"s35_beri{b}_q1"], NUM[f"s35_beri{b}_q3"] = f"{ex[f'ber{b}_inst_mediana']:.2f}", f"{ex[f'ber{b}_inst_q1']:.2f}", f"{ex[f'ber{b}_inst_q3']:.2f}"
        NUM[f"s35_beri{b}_cens_alto"], NUM[f"s35_beri{b}_cens_baixo"] = str(int(ex[f"ber{b}_inst_cens_alto"])), str(int(ex[f"ber{b}_inst_cens_baixo"]))
        NUM[f"s35_rho{b}_K"], NUM[f"s35_p{b}_K"] = gt.sgn(ex[f"rho{b}_K"]), gt.padj(ex[f"p{b}_K"])
        NUM[f"s35_it_Ubstar{b}"], NUM[f"s35_it_RP{b}"] = milhar(int(round(ex[f"it_U_bstar{b}"]))), milhar(int(round(ex[f"it_RP{b}"])))
        NUM[f"s35_it_ratio{b}"] = f"{ex[f'it_RP{b}'] / ex[f'it_U_bstar{b}']:.2f}"
    NUM["s35_brier"] = f"{ex.brier:.3f}"
    nv = lambda b: f"{b:g}".replace(".", "")  # noqa: E731
    ber = pd.read_csv(res / "analise_etapa35_ber.csv")
    for _, r in ber.iterrows():
        k = f"s35_ber_{r.braco}_{nv(r.nivel)}"
        NUM[k], NUM[k + "_lo"], NUM[k + "_hi"] = _ber_txt(r), f"{r.ic_lo:.2f}", f"{r.ic_hi:.2f}"
        NUM[k + "_lo90"], NUM[k + "_hi90"] = f"{r.ic90_lo:.2f}", f"{r.ic90_hi:.2f}"
        NUM[k + "_cens"] = f"{100 * (r.frac_cens_baixo + r.frac_cens_alto):.1f}"
    porc = pd.read_csv(res / "analise_etapa35_ber_conjunto.csv")
    for _, r in porc.iterrows():
        k = f"s35_ber{'X' if r.conjunto == 'X_FRESH' else 'S'}_{r.braco}_{nv(r.nivel)}"
        NUM[k], NUM[k + "_lo"], NUM[k + "_hi"] = _ber_txt(r), f"{r.ic_lo:.2f}", f"{r.ic_hi:.2f}"
    cu = pd.read_csv(res / "analise_etapa35_curva.csv")
    for _, r in cu.iterrows():
        k = nv(r.nivel)
        NUM[f"s35_gap_U_{k}"], NUM[f"s35_gUiso_{k}"] = f"{r.gap_U:.3f}", f"{r.gap_U_isotonico:.3f}"
        NUM[f"s35_dU_{k}"], NUM[f"s35_dU_{k}_lo"], NUM[f"s35_dU_{k}_hi"] = gt.sgn(r.dif_vs_1), gt.sgn(r.ic_lo), gt.sgn(r.ic_hi)
    NUM["s35_n_iso_viol"] = str(int((cu.gap_U - cu.gap_U_isotonico).abs().gt(1e-12).sum()))   # niveis em que a regressao isotonica mudou a media
    co = pd.read_csv(res / "analise_etapa35_corda.csv")
    for _, r in co.iterrows():
        NUM[f"s35_corda_{nv(r.r)}"], NUM[f"s35_vies_{nv(r.r)}"] = f"{r.ber_corda:.2f}", gt.sgn(r.vies)
    # mudanca das BER do nivel 1 entre a curva de cinco niveis (Estudo 34) e a de sete (atlas; exploratorio)
    f34 = RES / "analise_etapa34_ber.csv"
    if f34.exists():
        b34 = pd.read_csv(f34).set_index(["braco", "nivel"])
        dmax = max(abs(r.ber - b34.loc[(r.braco, r.nivel)].ber) for _, r in ber.iterrows() if (r.braco, r.nivel) in b34.index and r.nivel <= 1.0)
        NUM["s35_dber_max_1"] = f"{dmax:.2f}"
    else:
        b34 = None
    # tabela a: a BER do RP nas curvas de cinco e de sete niveis
    lb = ber.set_index(["braco", "nivel"])
    lc = porc.set_index(["conjunto", "braco", "nivel"])
    cens = lambda r: f"{100 * (r.frac_cens_baixo + r.frac_cens_alto):.1f}"  # noqa: E731
    lin = []
    for b in (0.5, 1.0, 2.0):
        r = lb.loc[("RP", b)]
        if b34 is not None and ("RP", b) in b34.index:
            q = b34.loc[("RP", b)]
            c34 = [f"{_ber_txt(q)} [{q.ic_lo:.2f}, {q.ic_hi:.2f}]", cens(q)]
        else:
            c34 = ["--", "--"]
        cel = lambda c: _ber_txt(lc.loc[(c, "RP", b)]) if (c, "RP", b) in lc.index else "--"  # noqa: E731
        lin.append(" & ".join([f"{b:g}", f"{r.gap:.3f}"] + c34 + [f"{_ber_txt(r)} [{r.ic_lo:.2f}, {r.ic_hi:.2f}]", cens(r), cel("X_FRESH"), cel("SYN_REP")]))
    gt.escreve("tab_s35a.tex", gt.tabela(
        "Study 35: budget-equivalence ratio (BER) of the adaptive weights (RP) at half, once and twice the budget on the 98 instances of Study 26, read off the isotonic curve of uniform selection with five "
        "levels (0.5 to 3 times the budget, Study 34) and with seven (the same plus 4 and 6 times, this study). 95\\% CI by instance bootstrap (10{,}000 resamples); $\\geq$ marks a lower bound (the arm is "
        "better than uniform selection at the largest budget of the curve); Cens.: share of resamples censored. The last two columns use the seven-level curve of each set of instances.",
        "tab:s35a", r"$b_0$ & Gap (\%) & BER, 5 levels [95\% CI] & Cens. (\%) & BER, 7 levels [95\% CI] & Cens. (\%) & New X & Synthetic", lin, "cccccccc"))
    # tabela c: a curva da uniforme em sete niveis
    ai = aa.set_index("id")
    lin = []
    for _, r in cu.iterrows():
        b = r.nivel
        dif = "0" if b == 1.0 else f"{gt.sgn(r.dif_vs_1)} [{gt.sgn(r.ic_lo)}, {gt.sgn(r.ic_hi)}]"
        lin.append(" & ".join([f"{b:g}", f"{r.gap_U:.3f}", f"{r.gap_U_isotonico:.3f}", dif, "new" if b in (4.0, 6.0) else ("Study 26" if b == 1.0 else "Study 34")]))
    gt.escreve("tab_s35c.tex", gt.tabela(
        "Study 35: mean gap (\\%) of uniform selection at each multiple of the budget on the 98 instances of Study 26; Iso.: the isotonic (non-increasing) fit used for the BER; differences from the "
        "budget 1 in pp [95\\% CI]; Source: the study whose runs are used.",
        "tab:s35c", r"Budget & Uniform & Iso. & Uniform $-$ uniform at 1 & Source", lin, "ccccc"))
    # tabela f: os testes confirmatorios
    hy = pd.read_csv(res / "analise_etapa35_hipoteses.csv")
    ok = dict(zip([h.split()[0] for h in hy.hipotese], hy.confirmada))
    r05, r2 = lb.loc[("RP", 0.5)], lb.loc[("RP", 2.0)]
    aval = lambda x: (not isinstance(x.censura, str) or x.censura == "") and x.frac_cens_baixo + x.frac_cens_alto <= 0.05  # noqa: E731
    neR = "" if aval(r05) and aval(r2) else " (n.e.)"
    NUM["s35_aval_R"] = "yes" if not neR else "no"
    g = lambda h: aa[aa.id.str.startswith(h + " ")].iloc[0]  # noqa: E731
    ci = lambda r: f"{gt.sgn(r.dif_pp)} [{gt.sgn(r.ic_lo)}, {gt.sgn(r.ic_hi)}]"  # noqa: E731
    lin = [" & ".join(["H230", r"$R$ = BER$_\mathrm{RP}(2)$/BER$_\mathrm{RP}(0.5)$, 90\% CI in [0.87, 1.15]", f"{ex.R:.2f} [{ex.R_ic90_lo:.2f}, {ex.R_ic90_hi:.2f}] (90\\%){neR}", "--", "yes" if ok["H230"] else "no"]),
           " & ".join(["H231", r"$R < 1$", f"{ex.R:.2f} [{ex.R_ic_lo:.2f}, {ex.R_ic_hi:.2f}]{neR}", gt.padj(h31.p_holm), "yes" if ok["H231"] else "no"])]
    for h, nome in (("H232", r"RP at 2 $-$ uniform at 4 $>0$"), ("H233", r"Uniform at 6 $-$ uniform at 3 $<0$")):
        r = g(h)
        lin.append(" & ".join([h, nome, ci(r), gt.padj(r.p_holm), "yes" if ok[h] else "no"]))
    gt.escreve("tab_s35f.tex", gt.tabela(
        "Study 35: confirmatory tests (Entry 176 of the log). H230 is an equivalence test; H231 to H233 form one Holm family of three. $R$ compares the BER of the adaptive weights at twice and at half "
        "the budget on the seven-level curve. Estimates in pp or as ratios [95\\% CI unless stated]; a BER censored at the edge of the curve, or with more than 5\\% of censored resamples, makes H230 and "
        "H231 not evaluable (n.e.; counted as not confirmed); $p$: Holm-adjusted within the family of three.",
        "tab:s35f", r"Hyp. & Prediction & Estimate [CI] & $p$ & Conf.", lin, "llccc"))


def estudo36(res=None):
    """Estudo 36 (os pesos com quatro vezes o orcamento e a uniforme com oito). Entradas 181 (pre-registro) e de resultados; prefixo s36. `res`: pasta dos arquivos do Estudo 36 (padrao RES; o ensaio usa
    outra). A curva tem oito niveis (0,5; 1; 1,5; 2; 3 dos Estudos 26 e 34; 4 e 6 do Estudo 35; 8 deste estudo); o RP tem quatro (0,5; 1; 2 dos Estudos 26 e 34; 4 deste estudo)."""
    res = RES if res is None else Path(res)
    if not (res / "analise_etapa36.csv").exists():
        print("estudo36: sem analise_etapa36.csv, nada gerado")
        return
    aa = pd.read_csv(res / "analise_etapa36.csv")
    macros_linhas("s36", aa[aa.vit_a.notna()])
    flags_hipoteses("s36", res / "analise_etapa36_hipoteses.csv", 234)
    NUM["s36_n_inst"] = str(int(aa.n_inst.iloc[0]))
    ev = pd.read_csv(res / "etapa36_eval.csv")
    NUM["s36_nruns"] = milhar(len(ev))
    NUM["s36_nruns_tot"] = milhar(len(ev) + 392 + 1176 + 98 * 2 * 9)             # mais os 392 do Estudo 35, os 1.176 do Estudo 34 e o nivel 1 reutilizado (9 bracos x 98 instancias x 2 seeds)
    NUM["s36_ninv"] = str(int((~ev.viavel.astype(bool)).sum()))
    ex = pd.read_csv(res / "analise_etapa36_extra.csv").iloc[0]
    h35 = aa[aa.id.str.startswith("H235 ")].iloc[0]
    for k in ("R4", "Q", "R2"):
        NUM[f"s36_{k}"], NUM[f"s36_{k}_lo"], NUM[f"s36_{k}_hi"] = f"{ex[k]:.2f}", f"{ex[k + '_ic_lo']:.2f}", f"{ex[k + '_ic_hi']:.2f}"
        NUM[f"s36_{k}90_lo"], NUM[f"s36_{k}90_hi"] = f"{ex[k + '_ic90_lo']:.2f}", f"{ex[k + '_ic90_hi']:.2f}"
        NUM[f"s36_p{k}"] = gt.padj(ex[f"p_ln{k}"])
    NUM["s36p_H235"], NUM["s36apr_H235"] = gt.padj(h35.p_holm), f"{h35.p_bruto:.3f}"
    NUM["s36_inc"], NUM["s36_inc_lo"], NUM["s36_inc_hi"] = gt.sgn(ex.inclinacao), gt.sgn(ex.inclinacao_ic_lo), gt.sgn(ex.inclinacao_ic_hi)
    for b in ("1", "2", "4"):
        NUM[f"s36_beri{b}_med"], NUM[f"s36_beri{b}_q1"], NUM[f"s36_beri{b}_q3"] = f"{ex[f'ber{b}_inst_mediana']:.2f}", f"{ex[f'ber{b}_inst_q1']:.2f}", f"{ex[f'ber{b}_inst_q3']:.2f}"
        NUM[f"s36_beri{b}_cens_alto"], NUM[f"s36_beri{b}_cens_baixo"] = str(int(ex[f"ber{b}_inst_cens_alto"])), str(int(ex[f"ber{b}_inst_cens_baixo"]))
        NUM[f"s36_rho{b}_K"], NUM[f"s36_p{b}_K"] = gt.sgn(ex[f"rho{b}_K"]), gt.padj(ex[f"p{b}_K"])
        NUM[f"s36_it_Ubstar{b}"], NUM[f"s36_it_RP{b}"] = milhar(int(round(ex[f"it_U_bstar{b}"]))), milhar(int(round(ex[f"it_RP{b}"])))
        NUM[f"s36_it_ratio{b}"] = f"{ex[f'it_RP{b}'] / ex[f'it_U_bstar{b}']:.2f}"
    NUM["s36_brier"] = f"{ex.brier:.3f}"
    nv = lambda b: f"{b:g}".replace(".", "")  # noqa: E731
    ber = pd.read_csv(res / "analise_etapa36_ber.csv")
    for _, r in ber.iterrows():
        k = f"s36_ber_{r.braco}_{nv(r.nivel)}"
        NUM[k], NUM[k + "_lo"], NUM[k + "_hi"] = _ber_txt(r), f"{r.ic_lo:.2f}", f"{r.ic_hi:.2f}"
        NUM[k + "_lo90"], NUM[k + "_hi90"] = f"{r.ic90_lo:.2f}", f"{r.ic90_hi:.2f}"
        NUM[k + "_cens"] = f"{100 * (r.frac_cens_baixo + r.frac_cens_alto):.1f}"
    porc = pd.read_csv(res / "analise_etapa36_ber_conjunto.csv")
    for _, r in porc.iterrows():
        k = f"s36_ber{'X' if r.conjunto == 'X_FRESH' else 'S'}_{r.braco}_{nv(r.nivel)}"
        NUM[k], NUM[k + "_lo"], NUM[k + "_hi"] = _ber_txt(r), f"{r.ic_lo:.2f}", f"{r.ic_hi:.2f}"
        NUM[k + "_cens"] = f"{100 * (r.frac_cens_baixo + r.frac_cens_alto):.1f}"
    cu = pd.read_csv(res / "analise_etapa36_curva.csv")
    for _, r in cu.iterrows():
        k = nv(r.nivel)
        NUM[f"s36_gap_U_{k}"], NUM[f"s36_gUiso_{k}"] = f"{r.gap_U:.3f}", f"{r.gap_U_isotonico:.3f}"
        NUM[f"s36_dU_{k}"], NUM[f"s36_dU_{k}_lo"], NUM[f"s36_dU_{k}_hi"] = gt.sgn(r.dif_vs_1), gt.sgn(r.ic_lo), gt.sgn(r.ic_hi)
    NUM["s36_n_iso_viol"] = str(int((cu.gap_U - cu.gap_U_isotonico).abs().gt(1e-12).sum()))   # niveis em que a regressao isotonica mudou a media
    co = pd.read_csv(res / "analise_etapa36_corda.csv")
    for _, r in co.iterrows():
        NUM[f"s36_corda_{nv(r.r)}"], NUM[f"s36_vies_{nv(r.r)}"] = f"{r.ber_corda:.2f}", gt.sgn(r.vies)
    # mudanca das BER do nivel 1 e do RP em 0,5 e 2 entre a curva de sete niveis (Estudo 35) e a de oito (exploratorio)
    f35 = RES / "analise_etapa35_ber.csv"
    if f35.exists():
        b35 = pd.read_csv(f35).set_index(["braco", "nivel"])
        dmax = max(abs(r.ber - b35.loc[(r.braco, r.nivel)].ber) for _, r in ber.iterrows() if (r.braco, r.nivel) in b35.index)
        NUM["s36_dber_max"] = f"{dmax:.2f}"
    else:
        b35 = None
    # tabela a: a BER do RP em 0,5, 1, 2 e 4 nas curvas de sete (Estudo 35) e de oito niveis
    lb = ber.set_index(["braco", "nivel"])
    lc = porc.set_index(["conjunto", "braco", "nivel"])
    cens = lambda r: f"{100 * (r.frac_cens_baixo + r.frac_cens_alto):.1f}"  # noqa: E731
    lin = []
    for b in (0.5, 1.0, 2.0, 4.0):
        r = lb.loc[("RP", b)]
        if b35 is not None and ("RP", b) in b35.index:
            q = b35.loc[("RP", b)]
            c35 = [f"{_ber_txt(q)} [{q.ic_lo:.2f}, {q.ic_hi:.2f}]", cens(q)]
        else:
            c35 = ["--", "--"]
        cel = lambda c: _ber_txt(lc.loc[(c, "RP", b)]) if (c, "RP", b) in lc.index else "--"  # noqa: E731
        lin.append(" & ".join([f"{b:g}", f"{r.gap:.3f}"] + c35 + [f"{_ber_txt(r)} [{r.ic_lo:.2f}, {r.ic_hi:.2f}]", cens(r), cel("X_FRESH"), cel("SYN_REP")]))
    gt.escreve("tab_s36a.tex", gt.tabela(
        "Study 36: budget-equivalence ratio (BER) of the adaptive weights (RP) at 0.5, 1, 2 and 4 times the budget on the 98 instances of Study 26, read off the isotonic curve of uniform selection with "
        "seven levels (0.5 to 6 times the budget, Study 35) and with eight (the same plus 8 times, this study); the weights at 4 times the budget are new. 95\\% CI by instance bootstrap (10{,}000 "
        "resamples); $\\geq$ marks a lower bound (the arm is better than uniform selection at the largest budget of the curve); Cens.: share of resamples censored. The last two columns use the "
        "eight-level curve of each set of instances.",
        "tab:s36a", r"$b_0$ & Gap (\%) & BER, 7 levels [95\% CI] & Cens. (\%) & BER, 8 levels [95\% CI] & Cens. (\%) & New X & Synthetic", lin, "cccccccc"))
    # tabela c: a curva da uniforme em oito niveis
    fonte = {1.0: "Study 26", 4.0: "Study 35", 6.0: "Study 35", 8.0: "new"}
    lin = []
    for _, r in cu.iterrows():
        b = r.nivel
        dif = "0" if b == 1.0 else f"{gt.sgn(r.dif_vs_1)} [{gt.sgn(r.ic_lo)}, {gt.sgn(r.ic_hi)}]"
        lin.append(" & ".join([f"{b:g}", f"{r.gap_U:.3f}", f"{r.gap_U_isotonico:.3f}", dif, fonte.get(b, "Study 34")]))
    gt.escreve("tab_s36c.tex", gt.tabela(
        "Study 36: mean gap (\\%) of uniform selection at each multiple of the budget on the 98 instances of Study 26; Iso.: the isotonic (non-increasing) fit used for the BER; differences from the "
        "budget 1 in pp [95\\% CI]; Source: the study whose runs are used.",
        "tab:s36c", r"Budget & Uniform & Iso. & Uniform $-$ uniform at 1 & Source", lin, "ccccc"))
    # tabela f: os testes confirmatorios
    hy = pd.read_csv(res / "analise_etapa36_hipoteses.csv")
    ok = dict(zip([h.split()[0] for h in hy.hipotese], hy.confirmada))
    r05, r1, r4 = lb.loc[("RP", 0.5)], lb.loc[("RP", 1.0)], lb.loc[("RP", 4.0)]
    aval = lambda x: (not isinstance(x.censura, str) or x.censura == "") and x.frac_cens_baixo + x.frac_cens_alto <= 0.05  # noqa: E731
    ne35 = "" if aval(r05) and aval(r4) else " (n.e.)"
    ne36 = "" if aval(r1) and aval(r4) else " (n.e.)"
    NUM["s36_aval_R4"], NUM["s36_aval_Q"] = ("yes" if not ne35 else "no"), ("yes" if not ne36 else "no")
    g = lambda h: aa[aa.id.str.startswith(h + " ")].iloc[0]  # noqa: E731
    ci = lambda r: f"{gt.sgn(r.dif_pp)} [{gt.sgn(r.ic_lo)}, {gt.sgn(r.ic_hi)}]"  # noqa: E731
    sim = lambda h: "yes" if ok[h] else "no"  # noqa: E731
    lin = [" & ".join(["H234", r"RP at 4 $-$ uniform at 4 $<0$", ci(g("H234")), gt.padj(g("H234").p_holm), sim("H234")]),
           " & ".join(["H235", r"$R_4$ = BER$_\mathrm{RP}(4)$/BER$_\mathrm{RP}(0.5)$ $< 1$", f"{ex.R4:.2f} [{ex.R4_ic_lo:.2f}, {ex.R4_ic_hi:.2f}]{ne35}", gt.padj(h35.p_holm), sim("H235")]),
           " & ".join(["H236", r"$Q$ = BER$_\mathrm{RP}(4)$/BER$_\mathrm{RP}(1)$, 90\% CI in [0.87, 1.15]", f"{ex.Q:.2f} [{ex.Q_ic90_lo:.2f}, {ex.Q_ic90_hi:.2f}] (90\\%){ne36}", "--", sim("H236")]),
           " & ".join(["H237", r"Uniform at 8 $-$ uniform at 6 $<0$", ci(g("H237")), gt.padj(g("H237").p_holm), sim("H237")])]
    gt.escreve("tab_s36f.tex", gt.tabela(
        "Study 36: confirmatory tests (Entry 181 of the log). H234, H235 and H237 form one Holm family of three; H236 is an equivalence test. $R_4$ and $Q$ compare the BER of the adaptive weights at four "
        "times the budget with those at half and at the reference budget on the eight-level curve. Estimates in pp or as ratios [95\\% CI unless stated]; a BER censored at the edge of the curve, or with "
        "more than 5\\% of censored resamples, makes H235 or H236 not evaluable (n.e.; counted as not confirmed); $p$: Holm-adjusted within the family of three.",
        "tab:s36f", r"Hyp. & Prediction & Estimate [CI] & $p$ & Conf.", lin, "llccc"))


def revisao_externa():
    """contas exploratorias post hoc do parecer externo (analisar_revisao_externa.py; Entrada 190)"""
    j = json.loads((RES / "analise_revisao_externa.json").read_text())
    r = j["RP_SRPi"]
    b = lambda lo, hi: f"[{lo:.2f}, {hi:.2f}]".replace("-", "$-$")  # noqa: E731
    NUM["rx_RP_SRPi_d"], NUM["rx_RP_SRPi_ci90"] = gt.sgn(r["dif"]), b(r["lo90"], r["hi90"])
    a = pd.DataFrame(j["auditoria"])
    for nome, q in (("cvrplib", a[a.cenario.isin(["S11_E1", "S11_E2"])]), ("large", a[a.cenario.isin(["S10", "S11_L"])])):
        NUM[f"rx_{nome}_n"], NUM[f"rx_{nome}_eq"], NUM[f"rx_{nome}_lo90"] = str(len(q)), str(int(q.eq010.sum())), f"{abs(q.lo90.min()):.2f}"
    for k, v in j["tempo_RP_U"].items():
        NUM[f"rx_tempo_{k}"] = f"{v:.2f}"


def main():
    fd = RES / "etapa22_rrt_delta0.json"
    if fd.exists():
        NUM["s22_delta0"] = f"{json.loads(fd.read_text())['delta0']:g}"
    for f in (estudo21, estudo22, estudo23, estudo24, estudo25, estudo26, estudo27, estudo28, estudo29, estudo30, estudo31, estudo32, estudo33, estudo34, estudo35, estudo36, revisao_externa):
        f()
