#!/usr/bin/env python3
"""
run_aos_etapa33.py
==================
Estudo 33 da Direcao A (diario, Entrada 167 -- pre-registro): ESCADA DE CONTRAFACTUAIS DOS PESOS ADAPTATIVOS E O METODO 'SONDA E COMPROMISSO'. No ALNS do CVRP com 21 operadores (P21) os pesos de Ropke e Pisinger (RP)
vencem a uniforme (U) por 0,30 pp nas 98 instancias novas do Estudo 26, e a repeticao estatica da sua alocacao MEDIA nas instancias de ajuste (SRPq, Estudo 30) recupera 0,19 pp disso (RP - SRPq = -0,11 pp,
Holm p 0,049). O resto do ganho pode vir de tres fontes, cada uma medida por um braco de repeticao ABERTA (sem realimentacao) construido de OUTRA execucao do RP na mesma instancia (validacao cruzada por seed):
  SRPi   mistura estatica cujos pesos sao o uso do RP na OUTRA seed da mesma instancia (alocacao por instancia)
  SRPit  mistura estatica por quarto do orcamento (fracao das avaliacoes de distancia gastas, como a temperatura): em cada quarto, o uso do RP naquele quarto na OUTRA seed (alocacao por instancia e no tempo)
  RP     os proprios pesos, com realimentacao dentro da execucao
Escada: RP - U = (SRPq - U) [alocacao global] + (SRPi - SRPq) [instancia] + (SRPit - SRPi) [tempo] + (RP - SRPit) [realimentacao].
Metodo: PTC ('sonda e compromisso') = o RP padrao ate a fracao f* do orcamento, depois os pesos congelados (a roleta continua com os pesos daquele momento, sem atualizacao); f* escolhido em {0,05; 0,10; 0,25; 0,50}
nas instancias de ajuste (SYN_TUNE, seeds 3000-3002, pelo menor gap medio; empate: o maior f). Com as mesmas sementes, o PTC e IDENTICO ao RP ate o congelamento.
Os bracos U, Uq, RP, S65, HG (Estudo 26) e SRPq (Estudo 30) sao reutilizados sem nova execucao nas MESMAS 98 instancias e seeds (1000 e 1001).
Modos (retomaveis por chave):
  --regressao   (i) 6 execucoes do Estudo 26 (RP e S65) reproduzidas exatamente com o executor deste estudo; (ii) o PTC com f = 1 e identico ao RP; (iii) a mistura por quartos com os quatro quartos iguais aos pesos
                da S65 e identica a S65
  --rp-fases    as 196 execucoes do RP do Estudo 26 repetidas com o registro do uso por quarto; cada uma tem de ser IDENTICA a do Estudo 26 (custo, iteracoes, usos, escores), senao o estudo para
  --calibrar | --selecionar   ajuste de f do PTC (4 x 72 execucoes)
  --eval        SRPi, SRPit e PTC nas 98 instancias x 2 seeds (588 execucoes)
Uso (WSL): python3 -u run_aos_etapa33.py --rp-fases --workers 11
"""
import argparse
import csv
import json
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_aos_etapa9 as r9  # noqa: E402
import run_aos_etapa18 as r18  # noqa: E402
import run_aos_etapa21 as r21  # noqa: E402
import run_aos_etapa23 as r23  # noqa: E402
import run_aos_etapa26 as r26  # noqa: E402
import run_aos_etapa4 as r4  # noqa: E402
from alns_loop import RopkePisingerPolitica  # noqa: E402
from alns_loop_rrt import rodar_alns_aceitacao  # noqa: E402

RES = r23.RES
CAMPOS = r23.CAMPOS
N_FASES = 4
FRACOES = (0.05, 0.10, 0.25, 0.50)
SEEDS_TUNE = r23.SEEDS_TUNE                       # 3000-3002
SEMENTES_AVAL = r26.SEMENTES_AVAL                 # 1000
SEEDS33 = r26.SEEDS26                             # 2 seeds por instancia
PADRAO_RP = dict(r21.PADRAO_RP)                   # rho 0,1; segmento 100
D21, R21 = r23.D21, r23.R21


# ------------------------------------------------------------------------------------------------ politicas novas
class RPCongelaPolitica(RopkePisingerPolitica):
    """RP de Ropke e Pisinger que para de aprender quando a fracao gasta do orcamento chega a f: da primeira atualizacao em que progresso() >= f em diante, os pesos ficam fixos (a roleta continua sobre eles;
    o escore do segmento em curso e descartado). Ate la, identico ao RP (mesmos sorteios)."""

    def __init__(self, k, rng, progresso, f, segmento=100, rho=0.1):
        super().__init__(k, rng, segmento=segmento, rho=rho)
        self.progresso, self.f = progresso, f
        self.congelada, self.n_ao_congelar = False, None

    def update(self, chosen, reward):
        if not self.congelada and self.progresso() >= self.f:
            self.congelada, self.n_ao_congelar = True, self.cont
        if self.congelada:
            self.n[chosen] += 1
            return False
        return super().update(chosen, reward)


class FasesEstaticaPolitica:
    """Mistura estatica por fase do orcamento: na fase m = min(N-1, floor(N * progresso())) amostra o operador com probabilidade proporcional a pesos[m][j] (o mesmo sorteio da EstaticaPolitica)."""
    b_t = 0.2

    def __init__(self, pesos_fase, progresso, rng):
        self.pesos_fase = [list(p) for p in pesos_fase]
        self.nf = len(self.pesos_fase)
        self.k = len(self.pesos_fase[0])
        self.n = [0] * self.k
        self.progresso, self.rng = progresso, rng

    def select_masked(self, allowed):
        m = min(self.nf - 1, int(self.nf * self.progresso()))
        w = [self.pesos_fase[m][j] for j in allowed]
        r = self.rng.random() * sum(w)
        acum = 0.0
        for j, wj in zip(allowed, w):
            acum += wj
            if r < acum:
                return j
        return allowed[-1]

    def update(self, chosen, reward):
        self.n[chosen] += 1
        return False


def fabricar33(sp, comp, k, rng, progresso):
    if sp["pol"] == "ptc":
        p = sp["params"]
        return RPCongelaPolitica(k, rng, progresso, p["f"], segmento=p["segmento"], rho=p["rho"]), "raw"
    if sp["pol"] == "fases":
        return FasesEstaticaPolitica(sp["pesos_fase_" + comp], progresso, rng), "score"
    return r18.fabricar(sp, comp, k, rng)


# ------------------------------------------------------------------------------------------------ executor (copia de run_aos_etapa23.executar_23 com o uso por quarto)
def executar_33(sp, nivel, conj, nome_inst, seed):
    D, R = D21, R21
    inst, cws = r9._instancia(conj, nome_inst)
    obj = r9._proxy(conj, nome_inst)
    max_rotas = inst.n_vehicles_ref if inst.vehicles_exact else None
    obj.chamadas = 0
    rng = random.Random(seed)
    kd, kr = len(D), len(R)
    orcamento = int(nivel * sp["kappa"] * inst.n_customers ** 2)
    progresso = lambda: obj.chamadas / orcamento  # noqa: E731
    pol_d, md = fabricar33(sp, "d", kd, random.Random(seed * 31 + 1), progresso)
    pol_r, mr = fabricar33(sp, "r", kr, random.Random(seed * 31 + 2), progresso)
    fase_d = [[0] * kd for _ in range(N_FASES)]
    fase_r = [[0] * kr for _ in range(N_FASES)]
    antes = [0]                                    # avaliacoes gastas no inicio da iteracao (= as do fim da anterior): a fase usada na selecao

    def on_it(it, jd, jr, sigma):
        m = min(N_FASES - 1, int(N_FASES * antes[0] / orcamento))
        fase_d[m][jd] += 1
        fase_r[m][jr] += 1
        antes[0] = obj.chamadas

    t0 = time.perf_counter()
    best, info = rodar_alns_aceitacao(obj, [list(r) for r in cws], rng, orcamento, pol_d, md, pol_r, mr, lambda: obj.chamadas, w0=sp["w0"], tf_fator=sp["tf"],
                                      max_rotas=max_rotas, destruir=D, reparar=R, novidade=sp["novidade"], q_escala=sp["q_escala"], on_iteracao=on_it)
    dt = time.perf_counter() - t0
    custo = inst.solution_cost(best)
    viavel, _ = inst.is_feasible(best)
    j = lambda v: "|".join(f"{x:g}" for x in v)  # noqa: E731
    params = {k_: v for k_, v in sp["params"].items()}
    params.update({"bracoid": sp["bracoid"], "q_escala": sp["q_escala"], "novidade": sp["novidade"]})
    if sp["pol"] == "ptc":
        params["n_ao_congelar_d"], params["n_ao_congelar_r"] = pol_d.n_ao_congelar, pol_r.n_ao_congelar
    return {"braco": sp["nome"], "config_id": sp["config_id"], "params": json.dumps(params, sort_keys=True), "nivel": nivel, "conjunto": conj,
            "instancia": inst.name, "n_customers": inst.n_customers, "seed": seed, "orcamento": orcamento, "custo": custo, "ref": inst.optimum,
            "gap_pct": 100 * (custo - inst.optimum) / inst.optimum, "viavel": viavel, "n_rotas": len([r for r in best if r]), "calls_usadas": obj.chamadas,
            "iteracoes": info["iteracoes"], "inviaveis": info["inviaveis"], "uso_d": j(info["uso_d"]), "uso_r": j(info["uso_r"]), "score_d": j(info["score_d"]),
            "score_r": j(info["score_r"]), "calls_d": j(info["calls_d"]), "calls_r": j(info["calls_r"]), "tempo_s": dt,
            "uso_d_fase": ";".join(j(v) for v in fase_d), "uso_r_fase": ";".join(j(v) for v in fase_r)}


def _worker33(args):
    return executar_33(*args)


def rodar33(tarefas, out_csv, pool, cada=50):
    feitos = set()
    if out_csv.exists() and out_csv.stat().st_size > 0:
        with open(out_csv, encoding="utf-8") as f:
            feitos = {(r["braco"], r["config_id"], float(r["nivel"]), r["instancia"], int(r["seed"])) for r in csv.DictReader(f)}
    pend = [t for t in tarefas if (t[0]["nome"], t[0]["config_id"], float(t[1]), t[3], t[4]) not in feitos]
    if not pend:
        return 0
    novo = (not out_csv.exists()) or out_csv.stat().st_size == 0
    with open(out_csv, "a", newline="", encoding="utf-8") as f_out:
        w = csv.DictWriter(f_out, fieldnames=CAMPOS)
        if novo:
            w.writeheader()
            f_out.flush()
        t0, feitas = time.perf_counter(), 0
        for linha in pool.imap_unordered(_worker33, pend, chunksize=1):
            w.writerow(linha)
            feitas += 1
            if feitas % cada == 0:
                f_out.flush()
                print(f"    {feitas}/{len(pend)}  {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    return len(pend)


# ------------------------------------------------------------------------------------------------ especificacoes
def spec_rp(nome, config_id):
    return r23.com_id(r23.spec23(nome, "RP", params=dict(PADRAO_RP), config_id=config_id), "RP")


def spec_ptc(nome, f, config_id):
    return r23.com_id(r23.spec23(nome, "ptc", params=dict(PADRAO_RP, f=f), config_id=config_id), "PTC")


def spec_estatica(nome, pd_, pr, config_id, bracoid):
    s = r23.spec23(nome, "static", config_id=config_id)
    s["pesos_d"], s["pesos_r"] = list(pd_), list(pr)
    return r23.com_id(s, bracoid)


def spec_fases(nome, fd, fr, config_id, bracoid):
    s = r23.spec23(nome, "fases", config_id=config_id)
    s["pesos_fase_d"], s["pesos_fase_r"] = [list(x) for x in fd], [list(x) for x in fr]
    return r23.com_id(s, bracoid)


def _vet(s):
    return [float(x) for x in str(s).split("|")]


def _fases(s):
    return [_vet(p) for p in str(s).split(";")]


def _norm(v):
    t = sum(v)
    assert t > 0, v
    return [x / t for x in v]


# ------------------------------------------------------------------------------------------------ regressao
def _confere(nv, lin, rotulo):
    assert nv["instancia"] == lin["instancia"] and int(nv["seed"]) == int(lin["seed"]), rotulo
    for campo in r21.CAMPOS_REG:
        assert str(nv[campo]) == str(lin[campo]), (rotulo, lin["instancia"], lin["seed"], campo, nv[campo], lin[campo])
    assert abs(float(nv["custo"]) - float(lin["custo"])) < 1e-9 and str(nv["viavel"]) == str(lin["viavel"]), (rotulo, lin["instancia"], lin["seed"])


def modo_regressao(workers):
    import pandas as pd
    rs = random.Random(33)
    e26 = pd.read_csv(RES / "etapa26_eval.csv")
    sp26 = r26.specs26()
    casos = []
    for a in ("RP", "S65"):
        d = e26[(e26.braco == f"s26_{a}") & (e26.conjunto == "SYN_REP") & (e26.n_customers == 100)]
        for i in rs.sample(sorted(d.instancia.unique()), 3):
            ref = d[d.instancia == i]
            lin = ref.iloc[rs.randrange(len(ref))]
            casos.append((f"{a} do Estudo 26", sp26[a], lin))
            if a == "RP":
                casos.append(("PTC com f = 1", spec_ptc("reg_PTC1", 1.0, "e26"), lin))
            else:
                s = sp26["S65"]
                casos.append(("quartos iguais a S65", spec_fases("reg_F65", [s["pesos_d"]] * N_FASES, [s["pesos_r"]] * N_FASES, "e26", "SRPit"), lin))
    tar = [(s, 1, lin.conjunto, lin.instancia, int(lin.seed)) for (_r, s, lin) in casos]
    with mp.Pool(min(workers, len(tar))) as pool:
        novas = pool.starmap(executar_33, tar)
    for (rot, _s, lin), nv in zip(casos, novas):
        _confere(nv, lin, rot)
        fd = _fases(nv["uso_d_fase"])
        assert [sum(c) for c in zip(*fd)] == _vet(nv["uso_d"]), (rot, "uso por quarto nao soma o uso total")
    print(f"REGRESSAO EXATA: OK ({len(casos)} execucoes: 3 do RP e 3 da S65 do Estudo 26 reproduzidas, e com elas o PTC com f = 1 identico ao RP e a mistura por quartos iguais identica a S65; "
          "o uso por quarto soma o uso total)", flush=True)


# ------------------------------------------------------------------------------------------------ RP com o uso por quarto
def modo_rp_fases(workers):
    import pandas as pd
    out = RES / "etapa33_rp_fases.csv"
    sp = spec_rp("s33_RPf", "e26")
    tar = [(sp, 1, c, n, SEMENTES_AVAL + sd) for c, n, _nc in r26.instancias26() for sd in range(SEEDS33)]
    print(f"RP com o uso por quarto: {len(tar)} execucoes", flush=True)
    with mp.Pool(workers) as pool:
        rodar33(tar, out, pool)
    e26 = pd.read_csv(RES / "etapa26_eval.csv")
    ref = {(r.instancia, int(r.seed)): r for r in e26[e26.braco == "s26_RP"].itertuples(index=False)}
    novo = pd.read_csv(out)
    assert len(novo) == len(tar), (len(novo), len(tar))
    for r in novo.to_dict("records"):
        _confere(r, ref[(r["instancia"], int(r["seed"]))]._asdict(), "RP com uso por quarto")
    print(f"RP com o uso por quarto: as {len(novo)} execucoes sao IDENTICAS as do Estudo 26", flush=True)


def pesos_cruzados():
    """{(instancia, seed): (uso_d, uso_r, fases_d, fases_r)} da OUTRA seed da mesma instancia, normalizados (cada quarto separadamente)."""
    import pandas as pd
    d = pd.read_csv(RES / "etapa33_rp_fases.csv")
    por = {(r["instancia"], int(r["seed"])): r for r in d.to_dict("records")}
    out = {}
    for (i, s) in por:
        o = por[(i, SEMENTES_AVAL + (1 - (s - SEMENTES_AVAL)))]
        out[(i, s)] = (_norm(_vet(o["uso_d"])), _norm(_vet(o["uso_r"])), [_norm(x) for x in _fases(o["uso_d_fase"])], [_norm(x) for x in _fases(o["uso_r_fase"])])
    return out


# ------------------------------------------------------------------------------------------------ ajuste de f do PTC
def modo_calibrar(workers):
    tar = []
    for f in FRACOES:
        sp = spec_ptc("cal33_PTC", f, f"f{f}")
        tar += [(sp, 1, "SYN_TUNE", n, s) for n in sorted(r4.nomes("SYN_TUNE"), reverse=True) for s in SEEDS_TUNE]
    print(f"ajuste de f do PTC: {len(tar)} execucoes", flush=True)
    with mp.Pool(workers) as pool:
        rodar33(tar, RES / "etapa33_calibracao.csv", pool)
    print("ajuste concluido", flush=True)


def modo_selecionar():
    import pandas as pd
    d = pd.read_csv(RES / "etapa33_calibracao.csv")
    d = d[d.viavel]
    n_ref = len(r4.nomes("SYN_TUNE")) * len(SEEDS_TUNE)
    cont = d.groupby("config_id").gap_pct.count()
    assert all(int(cont[f"f{f}"]) == n_ref for f in FRACOES), cont.to_dict()
    g = d.groupby("config_id").gap_pct.mean()
    melhor = min(FRACOES, key=lambda f: (round(float(g[f"f{f}"]), 12), -f))          # empate: o maior f (o mais proximo do RP)
    (RES / "etapa33_selecao.json").write_text(json.dumps({"f_estrela": melhor, "gap_ajuste": {str(f): float(g[f"f{f}"]) for f in FRACOES}}, indent=1))
    print(g.round(4).to_string())
    print(f"f* = {melhor}", flush=True)


# ------------------------------------------------------------------------------------------------ avaliacao
def tarefas_eval():
    fe = json.loads((RES / "etapa33_selecao.json").read_text())["f_estrela"]
    pc = pesos_cruzados()
    ptc = spec_ptc("s33_PTC", fe, "e33")
    tar = []
    for c, n, _nc in r26.instancias26():
        for sd in range(SEEDS33):
            s = SEMENTES_AVAL + sd
            nome = r9._instancia(c, n)[0].name
            ud, ur, fd, fr = pc[(nome, s)]
            tar.append((spec_estatica("s33_SRPi", ud, ur, "e33", "SRPi"), 1, c, n, s))
            tar.append((spec_fases("s33_SRPit", fd, fr, "e33", "SRPit"), 1, c, n, s))
            tar.append((ptc, 1, c, n, s))
    return tar


def modo_eval(workers):
    tar = tarefas_eval()
    print(f"eval Estudo 33 (P21, 98 instancias): {len(tar)} execucoes (SRPi, SRPit, PTC)", flush=True)
    with mp.Pool(workers) as pool:
        rodar33(tar, RES / "etapa33_eval.csv", pool)
    print("eval Estudo 33 concluido", flush=True)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for m in ("regressao", "rp-fases", "calibrar", "selecionar", "eval"):
        g.add_argument(f"--{m}", action="store_true")
    ap.add_argument("--workers", type=int, default=11)
    a = ap.parse_args()
    if a.regressao:
        return modo_regressao(a.workers)
    if a.rp_fases:
        return modo_rp_fases(a.workers)
    if a.calibrar:
        return modo_calibrar(a.workers)
    if a.selecionar:
        return modo_selecionar()
    return modo_eval(a.workers)


if __name__ == "__main__":
    main()
