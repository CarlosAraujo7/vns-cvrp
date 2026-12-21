#!/usr/bin/env python3
"""
run_aos_etapa34.py
==================
Estudo 34 da Direcao A (diario, Entrada 170 -- pre-registro): RAZAO DE EQUIVALENCIA EM ORCAMENTO (BER). No ALNS do CVRP com 21 operadores (P21), nas 98 instancias novas do Estudo 26, os pesos de Ropke e
Pisinger (RP) vencem a selecao uniforme (U) por 0,30 pp. A BER exprime uma vantagem em pontos percentuais como ORCAMENTO: BER_A(b0) = b* / b0, em que b* e o orcamento em que a curva do gap medio da uniforme
(interpolada linearmente no logaritmo do orcamento) cai ao gap medio do braco A no orcamento b0. Para isso a uniforme e rodada em cinco orcamentos e o RP em tres:
  U   nos niveis 0,5; 1,5; 2 e 3 (x 1.500 n^2)  -- o nivel 1 e o do Estudo 26 (reutilizado)
  RP  nos niveis 0,5 e 2                        -- o nivel 1 e o do Estudo 26 (reutilizado)
Mesmas configuracoes CONGELADAS do Estudo 26 (P21, recozimento com o cronograma de temperatura proporcional a fracao gasta do orcamento, a pontuacao dos Estudos 9 a 22), mesmas 98 instancias e seeds (1000 e 1001).
Os bracos dos Estudos 26, 30 e 33 no nivel 1 (HG, S65, Uq, SRPq, SRPi, SRPit, PTC) entram na analise sem nova execucao.
Modos (retomaveis por chave):
  --regressao   6 execucoes do Estudo 26 (3 de U e 3 de RP, nivel 1) reproduzidas EXATAMENTE com as especificacoes deste estudo
  --eval        6 x 196 = 1.176 execucoes (as maiores cargas, nivel x n^2, primeiro)
Uso (WSL): python3 -u run_aos_etapa34.py --eval --workers 11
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
NIVEIS34 = {"U": (0.5, 1.5, 2.0, 3.0), "RP": (0.5, 2.0)}
OUT34 = RES / "etapa34_eval.csv"


def specs34():
    """As especificacoes CONGELADAS de U e RP do Estudo 26, com outro nome e config_id (o nome nao entra na execucao)."""
    sp = r26.specs26()
    out = {}
    for a in NIVEIS34:
        s = dict(sp[a])
        s["nome"], s["config_id"] = f"s34_{a}", "e34"
        out[a] = s
    return out


def tarefas34():
    sp = specs34()
    tar = [(sp[a], nv, c, n, r26.SEMENTES_AVAL + sd, nc) for c, n, nc in r26.instancias26() for a in NIVEIS34 for nv in NIVEIS34[a] for sd in range(r26.SEEDS26)]
    tar.sort(key=lambda t: -t[1] * t[5] ** 2)                                # as maiores cargas primeiro (balanceia o pool)
    return [t[:5] for t in tar]


def modo_regressao(workers):
    import pandas as pd
    rs = random.Random(34)
    e26 = pd.read_csv(RES / "etapa26_eval.csv")
    sp = specs34()
    casos = []
    for a in NIVEIS34:
        sub = e26[e26.braco == f"s26_{a}"]
        for i in rs.sample(sorted(sub[sub.n_customers <= 220].instancia.unique()), 3):
            ref = sub[sub.instancia == i]
            casos.append((a, ref.iloc[rs.randrange(len(ref))]))
    tar = [(sp[a], 1, lin.conjunto, lin.instancia, int(lin.seed)) for a, lin in casos]
    with mp.Pool(min(workers, len(tar))) as pool:
        novas = pool.starmap(r23.executar_23, tar)
    for (a, lin), nv in zip(casos, novas):
        assert nv["instancia"] == lin.instancia, (a, nv["instancia"], lin.instancia)
        for campo in r21.CAMPOS_REG:
            assert str(nv[campo]) == str(lin[campo]), (a, lin.instancia, lin.seed, campo, nv[campo], lin[campo])
        assert abs(nv["custo"] - lin["custo"]) < 1e-9 and bool(nv["viavel"]) == bool(lin["viavel"]), (a, lin.instancia, lin.seed)
    print(f"REGRESSAO EXATA: OK ({len(casos)} execucoes do Estudo 26 reproduzidas com as especificacoes do Estudo 34)", flush=True)


def modo_eval(workers):
    tar = tarefas34()
    print(f"eval Estudo 34: {len(tar)} execucoes (U nos niveis {NIVEIS34['U']}, RP nos niveis {NIVEIS34['RP']}) em {len(set((t[2], t[3]) for t in tar))} instancias", flush=True)
    with mp.Pool(workers) as pool:
        r23.rodar23(tar, OUT34, pool, cada=1)                                 # grava cada execucao (com 2 processos um lote de 100 levaria horas)
    print("eval Estudo 34 concluido", flush=True)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--regressao", action="store_true")
    g.add_argument("--eval", action="store_true")
    ap.add_argument("--workers", type=int, default=11)
    a = ap.parse_args()
    return modo_regressao(a.workers) if a.regressao else modo_eval(a.workers)


if __name__ == "__main__":
    main()
