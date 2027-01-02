#!/usr/bin/env python3
"""
run_aos_etapa37.py
==================
Estudo 37 (diario, Entrada 191 -- pre-registro): A VANTAGEM DOS PESOS ADAPTATIVOS SOBREVIVE A UM CONFIGURADOR FORTE? ALNS do CVRP com 21 operadores (P21), 1.500 n^2 avaliacoes de distancia.
Bracos: U (uniforme) e RP (pesos de Ropke e Pisinger com os parametros padrao), sem ajuste; e tres familias ajustadas pelo irace (irace_etapa37.R), cada uma com TRES ajustes independentes (k = 1, 2, 3):
  Uq_k  uniforme com a escala da faixa de remocao (1 parametro; 300 execucoes por ajuste)
  RPt_k pesos adaptativos com rho, segmento e escala da faixa de remocao (3 parametros; 600)
  S_k   mistura estatica: peso e inclusao de cada operador e a escala da faixa de remocao (43 parametros; 2.400)
Seeds de avaliacao: RP 1000-1005; o ajuste k usa 1000 + 2(k-1) e a seguinte (as mesmas seis seeds do RP no conjunto dos tres ajustes); U 1000-1002.
Modos: --instancias | --regressao | --servir FAMILIA CONJUNTO CSV | --eval     (retomaveis por chave)
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_aos_etapa23 as r23  # noqa: E402
import run_aos_etapa21 as r21  # noqa: E402
import run_aos_etapa4 as r4  # noqa: E402
from instance import load_all  # noqa: E402
from solucao_inicial import obter_inicial  # noqa: E402

RES = r23.RES
AJUSTES = RES / "irace37"
KD, KR = len(r23.D21), len(r23.R21)
FAMILIAS, N_AJUSTES = ("Uq", "RPt", "S"), 3
N_INST = {"SYN37_TUNE": 40, "SYN37_EVAL": 160}
CAMPOS_ALVO = ["config", "instancia", "seed", "gap_pct", "viavel", "calls_usadas", "iteracoes", "tempo_s"]


def spec_config(familia, cfg, nome, config_id="e37"):
    """Especificacao de uma configuracao do irace (dicionario de parametros)."""
    q = float(cfg["q"])
    if familia == "Uq":
        sp = r23.spec23(nome, "U", q_escala=q, config_id=config_id)
    elif familia == "RPt":
        sp = r23.spec23(nome, "RP", params={"rho": float(cfg["rho"]), "segmento": int(cfg["segmento"])}, q_escala=q, config_id=config_id)
    else:
        sp = r23.spec23(nome, "static", q_escala=q, config_id=config_id)
        pesos = {}
        for letra, k in (("d", KD), ("r", KR)):
            v = [float(cfg[f"w{letra}{j}"]) if int(cfg[f"i{letra}{j}"]) else 0.0 for j in range(1, k + 1)]
            assert sum(v) > 0, cfg
            pesos[letra] = [x / sum(v) for x in v]
        sp["pesos_d"], sp["pesos_r"] = pesos["d"], pesos["r"]
    return r23.com_id(sp, familia)


def ler_config(txt):
    """'q=0.6;rho=0.1' -> dicionario."""
    return dict(p.split("=") for p in txt.split(";"))


def specs37():
    """{braco: (especificacao, seeds)}; as configuracoes finais do irace vem de irace37/final_<familia>_<k>.txt."""
    out = {"U": (r23.com_id(r23.spec23("s37_U", "U", config_id="e37"), "U"), [1000, 1001, 1002]),
           "RP": (r23.com_id(r23.spec23("s37_RP", "RP", params=dict(r21.PADRAO_RP), config_id="e37"), "RP"), list(range(1000, 1006)))}
    for fam in FAMILIAS:
        for k in range(1, N_AJUSTES + 1):
            cfg = ler_config((AJUSTES / f"final_{fam}_{k}.txt").read_text().strip())
            out[f"{fam}{k}"] = (spec_config(fam, cfg, f"s37_{fam}{k}"), [1000 + 2 * (k - 1), 1001 + 2 * (k - 1)])
    return out


def modo_instancias():
    for c, n_esp in N_INST.items():
        insts, tam = load_all(ROOT / "instances" / c), {}
        nomes = [i.name for i in insts]
        for inst in insts:
            n, cws = inst.name, obter_inicial(inst)
            ok, motivo = inst.is_feasible(cws)
            assert ok and inst.optimum and inst.optimum > 0 and sum(len(r) for r in cws) == inst.n_customers, (c, n, motivo)
            assert sum(inst.demands.values()) > 14 * inst.capacity, (c, n)
            assert not inst.vehicles_exact, (c, n)
            tam[inst.n_customers] = tam.get(inst.n_customers, 0) + 1
        assert len(nomes) == n_esp, (c, len(nomes))
        print(f"{c}: {len(nomes)} instancias {tam}", flush=True)
    print("INSTANCIAS: OK", flush=True)


def modo_regressao():
    """Execucoes do Estudo 26 (100 clientes) reproduzidas EXATAMENTE pelo caminho das configuracoes do irace: U (Uq com q = 1), Uq (q = 0,6), RP (RPt com os parametros padrao) e a mistura S65."""
    import pandas as pd
    import run_aos_etapa26 as r26
    e = pd.read_csv(RES / "etapa26_eval.csv")
    sp26 = r26.specs26()
    p = r21.PADRAO_RP
    s = sp26["S65"]
    cs = {"q": 1.0}
    for letra, v in (("d", s["pesos_d"]), ("r", s["pesos_r"])):
        for j, x in enumerate(v, 1):
            cs[f"w{letra}{j}"], cs[f"i{letra}{j}"] = x, int(x > 0)
    casos = {"U": ("Uq", {"q": 1.0}), "Uq": ("Uq", {"q": sp26["Uq"]["q_escala"]}), "RP": ("RPt", {"q": 1.0, "rho": p["rho"], "segmento": p["segmento"]}), "S65": ("S", cs)}
    rs = random.Random(37)
    for a, (fam, cfg) in casos.items():
        d = e[(e.braco == f"s26_{a}") & (e.conjunto == "SYN_REP") & (e.n_customers == 100)]
        lin = d.iloc[rs.randrange(len(d))]
        nv = r23.executar_23(spec_config(fam, cfg, "reg"), 1, lin.conjunto, lin.instancia, int(lin.seed))
        for campo in r21.CAMPOS_REG:
            assert str(nv[campo]) == str(lin[campo]), (a, lin.instancia, campo, nv[campo], lin[campo])
        assert abs(nv["custo"] - lin["custo"]) < 1e-9, (a, lin.instancia)
        print(f"  {a}: {lin.instancia} seed {lin.seed} identica", flush=True)
    print("REGRESSAO EXATA: OK (4 execucoes do Estudo 26)", flush=True)


def servir(familia, conjunto, out_csv, nivel):
    """Servidor do irace: le linhas 'config<TAB>instancia<TAB>seed' da entrada padrao, executa, grava a linha no CSV e so depois responde 'GAP <valor>' na saida padrao."""
    novo = not Path(out_csv).exists()
    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS_ALVO, lineterminator="\n")
        if novo:
            w.writeheader()
            f.flush()
        for linha in sys.stdin:
            cfg, inst, seed = linha.rstrip("\n").split("\t")
            r = r23.executar_23(spec_config(familia, ler_config(cfg), "ajuste"), nivel, conjunto, inst, int(seed))
            gap = r["gap_pct"] if r["viavel"] else 100.0 + r["gap_pct"]
            w.writerow(dict(config=cfg, instancia=inst, seed=seed, gap_pct=repr(float(gap)), viavel=r["viavel"], calls_usadas=r["calls_usadas"], iteracoes=r["iteracoes"], tempo_s=round(r["tempo_s"], 3)))
            f.flush()
            os.fsync(f.fileno())
            print(f"GAP {float(gap)!r}", flush=True)


def modo_eval(workers):
    sp = specs37()
    insts = r4.nomes("SYN37_EVAL")
    random.Random(37).shuffle(insts)                                          # ordem das instancias sorteada uma vez: uma parada no meio deixa blocos completos
    tar = [(s, 1, "SYN37_EVAL", n, sd) for n in insts for s, seeds in sp.values() for sd in seeds]
    print(f"eval Estudo 37: {len(tar)} execucoes ({', '.join(sp)}) em {len(insts)} instancias", flush=True)
    with mp.Pool(workers) as pool:
        r23.rodar23(tar, RES / "etapa37_eval.csv", pool, cada=1)
    print("eval Estudo 37 concluido", flush=True)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--instancias", action="store_true")
    g.add_argument("--regressao", action="store_true")
    g.add_argument("--eval", action="store_true")
    g.add_argument("--servir", nargs=3, metavar=("FAMILIA", "CONJUNTO", "CSV"))
    ap.add_argument("--nivel", type=float, default=1)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    if a.instancias:
        return modo_instancias()
    if a.regressao:
        return modo_regressao()
    if a.servir:
        return servir(*a.servir, a.nivel if a.nivel != 1 else 1)
    return modo_eval(a.workers)


if __name__ == "__main__":
    main()
