#!/usr/bin/env python3
"""
run_aos_etapa35.py
==================
Estudo 35 da Direcao A (diario, Entrada 176 -- pre-registro): EXTENSAO DA CURVA DA UNIFORME. No Estudo 34 a razao de equivalencia em orcamento (BER) do RP no dobro do orcamento ficou censurada em 42%
das reamostras (o RP com 2x passa da uniforme com 3x, o fim da curva), e as hipoteses H225/H226 (se o valor em orcamento da vantagem e constante ou encolhe) nao foram avaliaveis. Aqui a uniforme e rodada
em dois orcamentos maiores, nas mesmas 98 instancias e seeds:
  U   nos niveis 4 e 6 (x 1.500 n^2)  -- os niveis 0,5; 1; 1,5; 2; 3 vem dos Estudos 26 e 34 (reutilizados)
Mesma especificacao CONGELADA da uniforme do Estudo 26 (P21, recozimento com o cronograma de temperatura proporcional a fracao gasta do orcamento), mesmas 98 instancias e seeds (1000 e 1001).
Modos (retomaveis por chave):
  --regressao   3 execucoes da uniforme do Estudo 34 no nivel 3 reproduzidas EXATAMENTE com as especificacoes deste estudo
  --eval        2 x 196 = 392 execucoes (as maiores cargas, nivel x n^2, primeiro)
Uso (WSL): nice -n 19 python3 -u run_aos_etapa35.py --eval --workers 2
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
NIVEIS35 = {"U": (4.0, 6.0)}
OUT35 = RES / "etapa35_eval.csv"


def specs35():
    """A especificacao CONGELADA da uniforme do Estudo 26, com outro nome e config_id (o nome nao entra na execucao)."""
    sp = r26.specs26()
    out = {}
    for a in NIVEIS35:
        s = dict(sp[a])
        s["nome"], s["config_id"] = f"s35_{a}", "e35"
        out[a] = s
    return out


def tarefas35():
    sp = specs35()
    tar = [(sp[a], nv, c, n, r26.SEMENTES_AVAL + sd, nc) for c, n, nc in r26.instancias26() for a in NIVEIS35 for nv in NIVEIS35[a] for sd in range(r26.SEEDS26)]
    tar.sort(key=lambda t: -t[1] * t[5] ** 2)                                # as maiores cargas primeiro (balanceia o pool)
    return [t[:5] for t in tar]


def modo_regressao(workers):
    import pandas as pd
    rs = random.Random(35)
    e34 = pd.read_csv(RES / "etapa34_eval.csv")
    sp = specs35()
    sub = e34[(e34.braco == "s34_U") & (e34.nivel == 3.0)]
    casos = []
    for i in rs.sample(sorted(sub[sub.n_customers <= 220].instancia.unique()), 3):
        ref = sub[sub.instancia == i]
        casos.append(("U", ref.iloc[rs.randrange(len(ref))]))
    tar = [(sp[a], 3.0, lin.conjunto, lin.instancia, int(lin.seed)) for a, lin in casos]
    with mp.Pool(min(workers, len(tar))) as pool:
        novas = pool.starmap(r23.executar_23, tar)
    for (a, lin), nv in zip(casos, novas):
        assert nv["instancia"] == lin.instancia, (a, nv["instancia"], lin.instancia)
        for campo in r21.CAMPOS_REG:
            assert str(nv[campo]) == str(lin[campo]), (a, lin.instancia, lin.seed, campo, nv[campo], lin[campo])
        assert abs(nv["custo"] - lin["custo"]) < 1e-9 and bool(nv["viavel"]) == bool(lin["viavel"]), (a, lin.instancia, lin.seed)
    print(f"REGRESSAO EXATA: OK ({len(casos)} execucoes do Estudo 34, uniforme no nivel 3, reproduzidas com as especificacoes do Estudo 35)", flush=True)


def modo_eval(workers):
    tar = tarefas35()
    print(f"eval Estudo 35: {len(tar)} execucoes (U nos niveis {NIVEIS35['U']}) em {len(set((t[2], t[3]) for t in tar))} instancias", flush=True)
    with mp.Pool(workers) as pool:
        r23.rodar23(tar, OUT35, pool, cada=1)                                 # grava cada execucao
    print("eval Estudo 35 concluido", flush=True)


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
