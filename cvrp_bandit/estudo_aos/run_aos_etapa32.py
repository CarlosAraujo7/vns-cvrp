#!/usr/bin/env python3
"""
run_aos_etapa32.py
==================
Estudo 32 da Direcao A (diario, Entrada 161 -- pre-registro): REPLICAS DO AJUSTADOR. Em P21 do CVRP os pesos adaptativos (RP) vencem a mistura estatica ajustada com 33 avaliacoes (S33: -0,33 pp, Estudo 21) e no CVRPTW
a mistura vence os pesos (+0,47 pp, Estudo 28), mas cada S33 vem de UMA execucao do (1+4)-ES: a conclusao pode depender da sorte do ajustador. Aqui o ajuste inteiro (mesmas 24 instancias de ajuste, 33 avaliacoes
de 72 execucoes) e repetido DUAS vezes em cada problema com sementes do ES e sementes de execucao NOVAS, e as misturas resultantes sao avaliadas nas mesmas instancias e seeds dos Estudos 21 (51 instancias, 10 e
5 seeds) e 28 (56 de Solomon, 5 seeds), contra U, RP e S33 desses estudos (reutilizados). Replicas: 1 = ES semente +1, seeds de ajuste 4000-4002; 2 = ES semente +2, seeds 5000-5002.
Modos: --regressao | --ajuste {cvrp,tw} --rep {1,2} | --selecionar | --eval {cvrp,tw} (retomaveis por chave). Uso (WSL): python3 -u run_aos_etapa32.py --ajuste cvrp --rep 1 --workers 11
"""
import argparse
import json
import multiprocessing as mp
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_aos_etapa18 as r18  # noqa: E402
import run_aos_etapa21 as r21  # noqa: E402
import run_aos_etapa28 as r28  # noqa: E402

RES = r21.RES
SIGMA0 = r18.ES_SIGMA0_STATIC                     # 0,5
GER = 8                                           # 1 + 4 x 8 = 33 avaliacoes
SEEDS_REP = {1: [4000, 4001, 4002], 2: [5000, 5001, 5002]}
SEMENTE_ES = {("cvrp", 1): 20263201, ("cvrp", 2): 20263202, ("tw", 1): 20263211, ("tw", 2): 20263212}
KD = {"cvrp": 12, "tw": 12}
KR = {"cvrp": 9, "tw": 9}


def csv_ajuste(bloco, k):
    return RES / f"etapa32_ajuste_{bloco}_r{k}.csv"


def estado(bloco, k):
    return RES / f"etapa32_ajuste_{bloco}_r{k}_estado.json"


def nome_tune(bloco, k):
    return f"tune32_{bloco}_r{k}"


# ------------------------------------------------------------------------------------------------ regressao exata
def modo_regressao(workers):
    """Reproduz EXATAMENTE 3 execucoes da S33 do Estudo 21 (P21, instancias de ate 150 clientes) e 3 da S33 do Estudo 28 (Solomon): as especificacoes das misturas replicadas usam os mesmos executores."""
    import pandas as pd
    rs = random.Random(32)
    e21 = pd.read_csv(RES / "etapa21_eval_P21.csv")
    sp21 = r21.specs_eval("P21")["s21_P21_S33"]
    d = e21[(e21.braco == "s21_P21_S33") & (e21.n_customers <= 150)]
    c21 = [(sp21, d[d.instancia == i].iloc[0]) for i in rs.sample(sorted(d.instancia.unique()), 3)]
    e28 = pd.read_csv(RES / "etapa28_eval.csv")
    sp28 = r28.specs_eval()["s28_S33"]
    d = e28[e28.braco == "s28_S33"]
    c28 = [(sp28, d[d.instancia == i].iloc[0]) for i in rs.sample(sorted(d.instancia.unique()), 3)]
    with mp.Pool(6) as pool:
        n21 = pool.starmap(r21.executar_21, [(s, 1, lin.conjunto, lin.instancia, int(lin.seed)) for s, lin in c21])
        n28 = pool.starmap(r28.executar_28, [(s, 1, lin.conjunto, lin.instancia, int(lin.seed)) for s, lin in c28])
    for casos, novas in ((c21, n21), (c28, n28)):
        for (s, lin), nv in zip(casos, novas):
            assert nv["instancia"] == lin.instancia
            for campo in r21.CAMPOS_REG:
                assert str(nv[campo]) == str(lin[campo]), (s["nome"], lin.instancia, lin.seed, campo, nv[campo], lin[campo])
            assert abs(nv["custo"] - lin["custo"]) < 1e-9 and bool(nv["viavel"]) == bool(lin["viavel"])
    print("REGRESSAO EXATA: OK (3 execucoes da S33 do Estudo 21 e 3 da S33 do Estudo 28 reproduzidas)", flush=True)


# ------------------------------------------------------------------------------------------------ ajuste (ES) de cada replica
def modo_ajuste(bloco, k, workers):
    seeds = SEEDS_REP[k]
    out = csv_ajuste(bloco, k)
    nome = nome_tune(bloco, k)
    if bloco == "cvrp":
        n_ref = len(r21.nomes("SYN_TUNE")) * len(seeds)
    else:
        n_ref = len(r28.nomes(r28.TUNE_CONJ)) * len(seeds)
    with mp.Pool(workers) as mpool:
        def avaliar(theta, cid):
            if bloco == "cvrp":
                pd_, pr = r21.pesos_de_theta(theta, KD[bloco])
                sp = r21.spec21("P21", nome, "static", pesos_d=pd_, pesos_r=pr, config_id=cid)
                sp["params"] = {"theta": list(map(float, theta))}
                r21.rodar21(r21.tarefas_ajuste("P21", sp, seeds), out, mpool)
            else:
                pd_, pr = r28.pesos_de_theta(theta)
                sp = r28.spec28("P21", nome, "static", pesos_d=pd_, pesos_r=pr, config_id=cid)
                sp["params"] = {"theta": list(map(float, theta))}
                r28.rodar28(r28.tarefas_ajuste(sp, seeds), out, mpool)
            m, n = r18.r16.media_gap(out, nome, cid)
            assert n == n_ref, (bloco, k, cid, n, n_ref)
            return m

        r18.ES_GERACOES_18 = GER
        r18.es18(estado(bloco, k), [0.0] * (KD[bloco] + KR[bloco]), SIGMA0, SEMENTE_ES[(bloco, k)], avaliar, f"{bloco}/r{k}")
        assert json.loads(estado(bloco, k).read_text())["geracao"] == GER


def modo_selecionar():
    """Pesos de avaliacao (4 casas) da mistura de cada replica ja ajustada e o gap de ajuste do incumbente."""
    esc = {}
    for bloco in ("cvrp", "tw"):
        for k in (1, 2):
            f = estado(bloco, k)
            if not f.exists():
                continue
            est = json.loads(f.read_text())
            if est["geracao"] < GER:
                continue
            pd_, pr = (r21.pesos_eval(est["theta"], KD[bloco]) if bloco == "cvrp" else r28.pesos_eval(est["theta"]))
            esc[f"{bloco}_r{k}"] = {"theta": est["theta"], "pesos_d": pd_, "pesos_r": pr, "gap_ajuste": est["melhor"], "n_avaliacoes": 1 + 4 * GER}
            print(f"{bloco} replica {k}: gap de ajuste do incumbente {est['melhor']:.4f}", flush=True)
    (RES / "etapa32_selecao.json").write_text(json.dumps(esc, indent=1))


# ------------------------------------------------------------------------------------------------ avaliacao
def modo_eval(bloco, workers):
    esc = json.loads((RES / "etapa32_selecao.json").read_text())
    sp = {}
    for k in (1, 2):
        e = esc.get(f"{bloco}_r{k}")
        if e is None:
            continue
        nome = f"s32_{bloco}_r{k}"
        sp[f"r{k}"] = (r21.spec21("P21", nome, "static", pesos_d=e["pesos_d"], pesos_r=e["pesos_r"]) if bloco == "cvrp"
                       else r28.spec28("P21", nome, "static", pesos_d=e["pesos_d"], pesos_r=e["pesos_r"]))
    assert sp, "nenhuma replica ajustada"
    with mp.Pool(workers) as pool:
        if bloco == "cvrp":
            tar = [(s, 1, c, n, r21.SEMENTES_AVAL + sd) for c, n, ns, _nc in r21.instancias_aval() for s in sp.values() for sd in range(ns)]
            print(f"eval Estudo 32 (CVRP, P21): {len(tar)} execucoes ({', '.join(sp)})", flush=True)
            r21.rodar21(tar, RES / "etapa32_eval_cvrp.csv", pool)
        else:
            tar = [(s, 1, c, n, r28.SEMENTES_AVAL + sd) for c, n, _nc in r28.instancias_aval() for s in sp.values() for sd in range(r28.SEEDS_AVAL)]
            print(f"eval Estudo 32 (CVRPTW, P21): {len(tar)} execucoes ({', '.join(sp)})", flush=True)
            r28.rodar28(tar, RES / "etapa32_eval_tw.csv", pool)
    print(f"eval Estudo 32 {bloco} concluido", flush=True)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--regressao", action="store_true")
    g.add_argument("--ajuste", choices=("cvrp", "tw"))
    g.add_argument("--selecionar", action="store_true")
    g.add_argument("--eval", choices=("cvrp", "tw"))
    ap.add_argument("--rep", type=int, choices=(1, 2))
    ap.add_argument("--workers", type=int, default=11)
    a = ap.parse_args()
    if a.regressao:
        return modo_regressao(a.workers)
    if a.ajuste:
        assert a.rep, "--ajuste exige --rep"
        return modo_ajuste(a.ajuste, a.rep, a.workers)
    if a.selecionar:
        return modo_selecionar()
    return modo_eval(a.eval, a.workers)


if __name__ == "__main__":
    main()
