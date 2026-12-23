#!/usr/bin/env python3
"""
run_aos_etapa36.py
==================
Estudo 36 da Direcao A (diario, Entrada 181 -- pre-registro): OS PESOS COM QUATRO VEZES O ORCAMENTO. No Estudo 35 a BER do RP sem censura foi 1,99 (0,5x), 1,53 (1x) e 1,45 (2x); R = BER(2)/BER(0,5) =
0,73 [0,54; 0,98], mas R < 1 nao sobreviveu a Holm (0,059). Aqui o RP e rodado com 4x (o par mais distante de 0,5x) e a uniforme com 8x (para que a BER do RP em 4x nao fique censurada no fim da curva,
como a do RP em 2x no Estudo 34), nas mesmas 98 instancias e seeds:
  RP  no nivel 4   (x 1.500 n^2)   -- os niveis 0,5; 1; 2 vem dos Estudos 26 e 34
  U   no nivel 8                   -- os niveis 0,5; 1; 1,5; 2; 3; 4; 6 vem dos Estudos 26, 34 e 35
Mesmas especificacoes CONGELADAS de U e RP do Estudo 26 (P21, recozimento com o cronograma de temperatura proporcional a fracao gasta do orcamento), mesmas 98 instancias e seeds (1000 e 1001).
Modos (retomaveis por chave):
  --regressao   3 execucoes reproduzidas EXATAMENTE com as especificacoes deste estudo: 2 do RP do Estudo 34 no nivel 2 e 1 da uniforme do Estudo 35 no nivel 4
  --eval        2 x 196 = 392 execucoes (as maiores cargas, nivel x n^2, primeiro)
Uso (WSL): nice -n 19 python3 -u run_aos_etapa36.py --eval --workers 2
"""
import argparse
import multiprocessing as mp
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_aos_etapa21 as r21  # noqa: E402
import run_aos_etapa23 as r23  # noqa: E402
import run_aos_etapa26 as r26  # noqa: E402

RES = r23.RES
NIVEIS36 = {"RP": (4.0,), "U": (8.0,)}
OUT36 = RES / "etapa36_eval.csv"


def specs36():
    """As especificacoes CONGELADAS de U e RP do Estudo 26, com outro nome e config_id (o nome nao entra na execucao)."""
    sp = r26.specs26()
    out = {}
    for a in NIVEIS36:
        s = dict(sp[a])
        s["nome"], s["config_id"] = f"s36_{a}", "e36"
        out[a] = s
    return out


def tarefas36():
    sp = specs36()
    tar = [(sp[a], nv, c, n, r26.SEMENTES_AVAL + sd, nc) for c, n, nc in r26.instancias26() for a in NIVEIS36 for nv in NIVEIS36[a] for sd in range(r26.SEEDS26)]
    tar.sort(key=lambda t: -t[1] * t[5] ** 2)                                # as maiores cargas primeiro (balanceia o pool)
    return [t[:5] for t in tar]


def modo_regressao(workers):
    import pandas as pd
    rs = random.Random(36)
    sp = specs36()
    casos = []
    for arq, braco, a, nv, k in (("etapa34_eval.csv", "s34_RP", "RP", 2.0, 2), ("etapa35_eval.csv", "s35_U", "U", 4.0, 1)):
        e = pd.read_csv(RES / arq)
        sub = e[(e.braco == braco) & (e.nivel == nv)]
        for i in rs.sample(sorted(sub[sub.n_customers <= 220].instancia.unique()), k):
            ref = sub[sub.instancia == i]
            casos.append((a, nv, ref.iloc[rs.randrange(len(ref))]))
    tar = [(sp[a], nv, lin.conjunto, lin.instancia, int(lin.seed)) for a, nv, lin in casos]
    with mp.Pool(min(workers, len(tar))) as pool:
        novas = pool.starmap(r23.executar_23, tar)
    for (a, _nv, lin), nv in zip(casos, novas):
        assert nv["instancia"] == lin.instancia, (a, nv["instancia"], lin.instancia)
        for campo in r21.CAMPOS_REG:
            assert str(nv[campo]) == str(lin[campo]), (a, lin.instancia, lin.seed, campo, nv[campo], lin[campo])
        assert abs(nv["custo"] - lin["custo"]) < 1e-9 and bool(nv["viavel"]) == bool(lin["viavel"]), (a, lin.instancia, lin.seed)
    print(f"REGRESSAO EXATA: OK ({len(casos)} execucoes: 2 do RP do Estudo 34 no nivel 2 e 1 da uniforme do Estudo 35 no nivel 4, reproduzidas com as especificacoes do Estudo 36)", flush=True)


def modo_eval(workers):
    tar = tarefas36()
    print(f"eval Estudo 36: {len(tar)} execucoes (RP nos niveis {NIVEIS36['RP']}, U nos niveis {NIVEIS36['U']}) em {len(set((t[2], t[3]) for t in tar))} instancias", flush=True)
    with mp.Pool(workers) as pool:
        r23.rodar23(tar, OUT36, pool, cada=1)                                 # grava cada execucao
    print("eval Estudo 36 concluido", flush=True)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--regressao", action="store_true")
    g.add_argument("--eval", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    return modo_regressao(a.workers) if a.regressao else modo_eval(a.workers)


if __name__ == "__main__":
    main()
