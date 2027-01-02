#!/usr/bin/env python3
"""
checar_afirmacoes.py
====================
Confere, direto das tabelas de testes confirmatorios, as afirmacoes UNIVERSAIS do manuscrito (as que dizem "nenhuma",
"todas", "em nenhum estudo"), porque um unico contraste em contrario as derruba:

  U1  nos Estudos do CVRP (S1-S11) nenhuma politica adaptativa (nem ajustada, nem de outras familias) supera a selecao
      uniforme (ou a ordem aleatoria dentro do VND) com significancia apos Holm: nenhum contraste confirmatorio
      "politica - baseline" com dif < 0 e p ajustado < 0,05. No TSP (Estudo 13, VND) essa afirmacao e FALSA e o script lista
      as excecoes (U1t); a afirmacao que vale no TSP e U5;
  U2  o HG-UCB (literal ou sensivel a custo) nunca e significativamente melhor que a baseline nao adaptativa nos estudos do CVRP;
  U5  no TSP (Estudo 13), toda politica que supera a uniforme com significancia e, no mesmo cenario, significativamente PIOR que a
      ordem fixa de custo crescente sem aprendizado (analise pos-hoc, Holm sobre a familia pos-hoc);
  U7  no teste prospectivo (Estudo 15; oito pools aninhados do TSP e do CVRPTW) nenhuma politica e significativamente melhor que a
      descida de ordem fixa do MESMO pool (familia exploratoria de 6 contrastes por pool);
  U9  no ILS do PyVRP (Estudo 17, CVRP) nenhuma politica adaptativa e significativamente melhor que o conjunto padrao P6, o padrao com SWAP* (P7)
      nem a mistura estatica ajustada (familia pre-registrada de 42 contrastes, Holm m=21 por nivel); contra a uniforme (familia de 16) tambem nenhuma;
  U8  no ALNS sob janelas de tempo (Estudo 16) nenhuma politica adaptativa e significativamente melhor que a mistura estatica
      ajustada (0 de 7); em relacao ao reparo unico fixo a afirmacao e FALSA para exatamente uma politica, o HG-UCB (H83 refutada,
      familia pre-registrada de 14 contrastes politica - {static, fixrep}, Holm); o script lista a excecao e falha se o conjunto de
      excecoes mudar;
  U10 no ALNS sob janelas de tempo com ESFORCO DE AJUSTE IGUAL (Estudo 18; 33 avaliacoes por metodo) nenhuma politica online, inclusive as que
      enxergam o estado da busca (UCB1 contextual, LinUCB, Q-learning), nem o RP retunado nem o RP sobre o prior (tilt), e significativamente melhor
      que a mistura estatica retunada nem que as misturas offline por fase e log-linear (familia pre-registrada D de 15 contrastes, Holm m=15).
      Resultado: a afirmacao pre-registrada e FALSA em exatamente um contraste, o hibrido `tilt` (pesos de Ropke e Pisinger modulados pela mistura
      ajustada) contra a mistura por FASE (-0,23 pp), que e numericamente PIOR que a mistura estatica; contra a mistura estatica o `tilt` nao e
      significativo apos Holm (-0,14 pp, p aj. 0,17; indicio levado ao Estudo 19). O script lista as excecoes e falha se o conjunto mudar (ESPERADO_U10);
  U11 no ALNS do CVRP e do TSP com esforco total de ajuste controlado (Estudo 20) nenhuma politica online (o RP retunado, o hibrido `tilt`, o hibrido
      com hiperparametros padrao e o hibrido sobre a mistura de 65 avaliacoes) e significativamente melhor que a mistura estatica de esforco igual ou
      menor: nenhum dos cinco contrastes pre-registrados H111, H112, H113, H118 e H119 (agregado de 113 instancias) tem dif < 0 com p < 0,05 (H111 e
      H119 sem correcao, H112 e H113 com Holm m=4, H118 com Holm m=3); o script lista os significativamente PIORES (H112, o hibrido ajustado contra a
      mistura de 65 avaliacoes, e H118, o RP contra a mistura) e falha se o conjunto mudar (ESPERADO_U11_PIOR);
  U6  no CVRPTW (Estudo 14) politicas superam a uniforme (U1w lista), mas NENHUMA politica e significativamente melhor que a melhor
      alternativa nao adaptativa (a ordem fixa de custo crescente, a de menor gap medio em E1 e E2): nenhum contraste
      politica - FOC_custo com dif < 0 e p ajustado < 0,05 (familia exploratoria de 18 testes);
  U3  a variante literal do HG-UCB e pior que a normalizada nos dois orcamentos (74/74);
  U4  os efeitos estruturais (termino, ordem aleatoria, conjunto de operadores) sao significativos e maiores que 0,2pp.
Uso: python checar_afirmacoes.py     (sai com codigo 1 se alguma afirmacao falhar)
"""
import sys
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parent.parent.parent / "results" / "aos_study"
falhas = []
ESPERADO_U10 = [("tilt", "sched")]      # excecoes conhecidas de U10 (Estudo 18, familia D): o hibrido tilt contra a mistura por fase
ESPERADO_U11_PIOR = ["H112", "H118"]  # contrastes de U11 (Estudo 20) em que a politica e significativamente PIOR que a mistura (nenhum e melhor)


def ler(nome):
    p = RES / nome
    return pd.read_csv(p) if p.exists() else None


def aos_vs_baseline():
    """(estudo, id/contraste, a, b, dif, p_holm) para os contrastes 'politica adaptativa - baseline nao adaptativa'."""
    linhas = []
    d1 = ler("analise_confirmatoria.csv")
    for _, r in d1.iterrows():
        if r.b == "uniforme" and r.a != "uniforme":
            linhas.append(("S1", f"B={r.B}", r.a, r.b, r.dif_media_pp, r.p_holm))
    d2 = ler("analise_etapa2_confirmatoria.csv")
    for _, r in d2[d2.id.isin(["D1", "D2", "D3", "D4"])].iterrows():
        linhas.append(("S2", f"{r.id} B={r.B}", r.a, r.b, r.dif_pp, r.p_holm))
    d3 = ler("analise_etapa3_confirmatoria.csv")
    for _, r in d3[d3.id.str.contains("vsU") & ~d3.id.str.contains("FOC")].iterrows():
        linhas.append(("S3", f"{r.id} E{int(r.E)}", r.a, r.b, r.dif_pp, r.p_holm))
    d4 = ler("analise_etapa4_confirmatoria.csv")
    for _, r in d4[d4.id.isin(["V1", "V2", "V3", "V4"])].iterrows():
        linhas.append(("S4", f"{r.id} E{int(r.nivel)}", r.a, r.b, r.dif_pp, r.p_holm))
    for _, r in d4[d4.id.isin(["W3", "W4", "W5", "W6"])].iterrows():
        linhas.append(("S4val", r.id, r.a, r.b, r.dif_pp, r.p_holm))
    d6 = ler("analise_etapa6_confirmatoria.csv")
    if d6 is not None:
        for _, r in d6[d6.grupo == "confirmatorio"].iterrows():
            linhas.append(("S6", f"{r.id} E{int(r.nivel)}", r.a, r.b, r.dif_pp, r.p_holm))
    d7 = ler("analise_etapa7_confirmatoria.csv")
    if d7 is not None:
        # Estudo 7 (HGS-CVRP): 4 politicas adaptativas x 2 pontos de controle x 2 populacoes contra a ordem aleatoria
        for _, r in d7[(d7.grupo == "confirmatorio") & (d7.a != "fixed")].iterrows():
            linhas.append(("S7", f"{r.a} {r['pop']} g{int(r.ponto)}", r.a, r.b, r.dif_pp, r.p_holm))
    # Estudo 10 (instancias grandes) e Estudo 11 (SWAP* eficiente): mesmos operadores deterministas, so mudam o tamanho e o custo do SWAP*
    d10 = ler("analise_etapa10_confirmatoria.csv")
    if d10 is not None:
        for _, r in d10[d10.grupo == "confirmatorio"].iterrows():
            linhas.append(("S10", r.id, r.a, r.b, r.dif_pp, r.p_holm))
    d11 = ler("analise_etapa11_confirmatoria.csv")
    if d11 is not None:
        for _, r in d11[d11.grupo == "familiaA"].iterrows():
            linhas.append(("S11", f"{r.a} {r.cenario}", r.a, r.b, r.dif_pp, r.p_holm))
    d17 = ler("analise_etapa17_a.csv")
    if d17 is not None:
        # Estudo 17 (ILS do PyVRP, CVRP): o primario e os 15 secundarios, politica (ou mistura estatica) - uniforme sobre os 7 conjuntos
        for _, r in d17[d17.grupo.isin(["primario", "secundario"])].iterrows():
            linhas.append(("S17", r.id, r.a, r.b, r.dif_pp, r.p_holm))
    d14 = ler("analise_etapa14_v.csv")
    if d14 is not None:
        for _, r in d14[d14.grupo == "familiaA"].iterrows():
            linhas.append(("S14", f"{r.a} {r.cenario}", r.a, r.b, r.dif_pp, r.p_holm))
    d13 = ler("analise_etapa13_v.csv")
    if d13 is not None:
        # Estudo 13 (TSP, VND): 7 politicas x 3 cenarios contra a uniforme (familia A pre-registrada, Holm m=21)
        for _, r in d13[d13.grupo == "familiaA"].iterrows():
            linhas.append(("S13", f"{r.a} {r.cenario}", r.a, r.b, r.dif_pp, r.p_holm))
    return pd.DataFrame(linhas, columns=["estudo", "contraste", "a", "b", "dif_pp", "p_holm"])


def so_cvrp(todos):
    """os contrastes do CVRP (S1-S4, S6, S7, S10, S11): as afirmacoes U1/U2 e as macros u_* do texto valem SO para eles"""
    return todos[~todos.estudo.isin(["S13", "S14"])]


def main():
    todos = aos_vs_baseline()
    t = so_cvrp(todos)
    tsp = todos[todos.estudo == "S13"]
    tw = todos[todos.estudo == "S14"]
    print(f"{len(t)} contrastes 'politica adaptativa (ou mistura estatica) - baseline nao adaptativa' no CVRP (S1-S4, S6, S7, S10, S11, S17)")
    melhores = t[(t.dif_pp < 0) & (t.p_holm < 0.05)]
    print("U1: contrastes do CVRP com a politica significativamente MELHOR:", len(melhores))
    if len(melhores):
        falhas.append("U1")
        print(melhores.to_string(index=False))
    piores = t[(t.dif_pp > 0) & (t.p_holm < 0.05)]
    print(f"    contrastes do CVRP com a politica significativamente PIOR: {len(piores)}")
    print(piores.to_string(index=False))
    # as macros u_* do texto (numeros.json, geradas por gerar_tabelas.py) devem ser EXATAMENTE estas contagens: o texto afirma "nenhum de u_n contrastes"
    # para o CVRP, e uma versao antiga as calculava tambem com o TSP e o CVRPTW (129 contrastes, 13 deles melhores)
    import json
    nj = Path(__file__).resolve().parent / "numeros.json"
    if nj.exists():
        num = json.loads(nj.read_text(encoding="utf-8"))
        esperado = {"u_n": len(t), "u_better": len(melhores), "u_worse": len(piores)}
        for k, v in esperado.items():
            if str(num.get(k)) != str(v):
                print(f"    MACRO {k} = {num.get(k)} no texto, mas o checador conta {v}")
                falhas.append(f"macro {k}")
        mix = t.a.str.contains("static")   # Entrada 190: o texto separa as politicas adaptativas da mistura estatica
        for nome, q in (("pol", t[~mix]), ("mix", t[mix])):
            for suf, v in (("n", len(q)), ("better", ((q.dif_pp < 0) & (q.p_holm < 0.05)).sum()), ("worse", ((q.dif_pp > 0) & (q.p_holm < 0.05)).sum())):
                if str(num.get(f"u_{nome}_{suf}")) != str(int(v)):
                    print(f"    MACRO u_{nome}_{suf} = {num.get(f'u_{nome}_{suf}')} no texto, mas o checador conta {v}")
                    falhas.append(f"macro u_{nome}_{suf}")
    hg = t[t.a.str.contains("hgucb") | (t.a == "hg")]   # "hg" = HG-UCB-lite do Estudo 7
    mh = hg[(hg.dif_pp < 0) & (hg.p_holm < 0.05)]
    print(f"U2: HG-UCB significativamente melhor (CVRP): {len(mh)} de {len(hg)} contrastes; "
          f"significativamente pior: {int(((hg.dif_pp > 0) & (hg.p_holm < 0.05)).sum())}")
    if len(mh):
        falhas.append("U2")
    if len(tsp):
        mt = tsp[(tsp.dif_pp < 0) & (tsp.p_holm < 0.05)]
        pt = tsp[(tsp.dif_pp > 0) & (tsp.p_holm < 0.05)]
        print(f"U1t (TSP, Estudo 13, {len(tsp)} contrastes): politica significativamente melhor que a uniforme em {len(mt)}, pior em {len(pt)}")
        print(mt.to_string(index=False))
        d13o = ler("analise_etapa13_ordem.csv")
        if d13o is None:
            falhas.append("U5 (sem analise_etapa13_ordem.csv)")
        else:
            ok5, n5 = True, 0
            for _, r in mt.iterrows():
                pol, cen = r.a, r.contraste.split(" ", 1)[1]
                rr = d13o[(d13o.a == "FOC_asc") & (d13o.b == pol) & (d13o.cenario == cen)]
                if rr.empty:
                    print(f"    sem contraste de ordem fixa para {pol} em {cen}")
                    ok5 = False
                    continue
                rr = rr.iloc[0]
                dom = bool(rr.dif_pp < 0 and rr.p_holm < 0.05)
                print(f"    {pol} em {cen}: ordem fixa crescente - politica = {rr.dif_pp:+.2f} pp (p Holm {rr.p_holm:.4f}) -> {'domina' if dom else 'NAO domina'}")
                ok5 &= dom
                n5 += 1
            print(f"U5: toda politica que supera a uniforme no TSP e dominada pela ordem fixa de custo crescente: {ok5} ({n5} contrastes)")
            if not ok5:
                falhas.append("U5")
    if len(tw):
        mw = tw[(tw.dif_pp < 0) & (tw.p_holm < 0.05)]
        pw = tw[(tw.dif_pp > 0) & (tw.p_holm < 0.05)]
        print(f"U1w (CVRPTW, Estudo 14, {len(tw)} contrastes): politica significativamente melhor que a uniforme em {len(mw)}, pior em {len(pw)}")
        print(mw.to_string(index=False))
        d14 = ler("analise_etapa14_v.csv")
        foc = d14[(d14.grupo == "explor_X") & (d14.b == "FOC_custo")]
        n6 = int(((foc.dif_pp < 0) & (foc.p_holm < 0.05)).sum())
        print(f"U6: politicas significativamente melhores que a ordem fixa de custo crescente: {n6} de {len(foc)} contrastes")
        if n6 > 0 or len(foc) == 0:
            falhas.append("U6")
    d15 = ler("analise_etapa15_foc.csv")
    if d15 is not None:
        n7 = int(((d15.dif_pp < 0) & (d15.p_holm < 0.05)).sum())
        print(f"U7 (Estudo 15, 8 pools): politicas significativamente melhores que o FOC do mesmo pool: {n7} de {len(d15)} contrastes")
        if n7 > 0:
            falhas.append("U7")
    d17 = ler("analise_etapa17_a.csv")
    if d17 is not None:
        m17 = d17[d17.grupo == "melhor_nao_adaptativo"]
        n9 = int(((m17.dif_pp < 0) & (m17.p_holm < 0.05)).sum())
        print(f"U9 (Estudo 17, PyVRP): politicas significativamente melhores que P6, P7 ou a mistura estatica: {n9} de {len(m17)} contrastes")
        if n9 > 0 or len(m17) != 42:
            falhas.append("U9")
    d16 = ler("analise_etapa16_a.csv")
    if d16 is not None:
        m16 = d16[d16.grupo == "melhor_nao_adaptativo"]
        m8 = m16[(m16.dif_pp < 0) & (m16.p_holm < 0.05)]
        print(f"U8 (Estudo 16, ALNS no CVRPTW): politicas significativamente melhores que a mistura estatica ou o reparo fixo: {len(m8)} de {len(m16)} contrastes")
        for _, r in m8.iterrows():
            print(f"    excecao: {r.a} - {r.b} = {r.dif_pp:.2f} pp (p Holm {r.p_holm:.4f})")
        if len(m16) != 14 or sorted(zip(m8.a, m8.b)) != [("hgucb", "fixrep")]:
            falhas.append("U8")
    d18 = ler("analise_etapa18.csv")
    if d18 is not None:
        m18 = d18[d18.grupo == "D"]
        m10 = m18[(m18.dif_pp < 0) & (m18.p_holm < 0.05)]
        print(f"U10 (Estudo 18, ALNS no CVRPTW, ajuste igual): politicas online significativamente melhores que a mistura estatica retunada ou as misturas "
              f"por fase/estado: {len(m10)} de {len(m18)} contrastes")
        for _, r in m10.iterrows():
            print(f"    excecao: {r.a} - {r.b} = {r.dif_pp:.2f} pp (p Holm {r.p_holm:.4f})")
        if len(m18) != 15 or sorted(zip(m10.a, m10.b)) != sorted(ESPERADO_U10):
            falhas.append("U10")
    d20 = ler("analise_etapa20.csv")
    if d20 is not None:
        c11 = d20[d20.id.str.match(r"H(111|112|113|118|119) ")].copy()
        c11["h"] = c11.id.str.split(" ").str[0]
        melhor = c11[(c11.dif_pp < 0) & (c11.p_holm < 0.05)]
        pior = c11[(c11.dif_pp > 0) & (c11.p_holm < 0.05)]
        print(f"U11 (Estudo 20, ALNS do CVRP e do TSP, esforco total controlado): politicas online significativamente melhores que a mistura: "
              f"{len(melhor)} de {len(c11)} contrastes; significativamente piores: {sorted(pior.h)}")
        for _, r in pior.iterrows():
            print(f"    pior: {r.id} = {r.dif_pp:+.3f} pp (p {r.p_holm:.4f})")
        if len(c11) != 5 or len(melhor) != 0 or sorted(pior.h) != sorted(ESPERADO_U11_PIOR):
            falhas.append("U11")
    d21 = ler("analise_etapa21.csv")
    if d21 is not None:
        # U12 (Estudo 21, ALNS do CVRP com 21 operadores): nenhuma mistura estatica ajustada (33 ou 65 avaliacoes; a de 129 e a de 65) e significativamente melhor que a uniforme, e os pesos
        # adaptativos sem ajuste sao significativamente melhores que cada uma delas; o HG-UCB nao e significativamente melhor que a uniforme.
        g = lambda i: d21[d21.id == i].iloc[0] if (d21.id == i).any() else d21[d21.id.str.startswith(i + " ")].iloc[0]  # noqa: E731
        s33u, s65u, rp_s33, rp_s65, hg_u = g("H125"), g("S65-U@P21"), g("H120"), g("RP-S65@P21") if (d21.id == "RP-S65@P21").any() else g("S65-RP@P21"), g("H126")
        ok12 = bool(not (s33u.dif_pp < 0 and s33u.p_holm < 0.05) and not (s65u.dif_pp < 0 and s65u.p_bruto < 0.05) and rp_s33.dif_pp < 0 and rp_s33.p_holm < 0.05
                    and not (hg_u.dif_pp < 0 and hg_u.p_holm < 0.05))
        ok12b = (d21.id == "RP-S65@P21").any() and bool(g("RP-S65@P21").dif_pp < 0 and g("RP-S65@P21").p_bruto < 0.05) or (d21.id == "S65-RP@P21").any() and bool(g("S65-RP@P21").dif_pp > 0 and g("S65-RP@P21").p_bruto < 0.05)
        print(f"U12 (Estudo 21, P21): nenhuma mistura ajustada melhor que a uniforme, pesos adaptativos melhores que a mistura de 33 (H120) e de 65 avaliacoes, HG-UCB nao melhor que a uniforme: {ok12 and ok12b}")
        if not (ok12 and ok12b):
            falhas.append("U12")
        # U20 (Estudo 21, P12): com 12 operadores os pesos adaptativos e a mistura de 33 avaliacoes sao equivalentes (H127: IC90% em +-0,10 pp) e nenhuma das tres terciarias e significativa
        if (d21.id.str.startswith("H127 ")).any():
            h27 = d21[d21.id.str.startswith("H127 ")].iloc[0]
            ok20 = bool(h27.equiv_010) and all(d21[d21.id.str.startswith(f"H{i} ")].iloc[0].p_holm >= 0.05 for i in (127, 128, 129))
            print(f"U20 (Estudo 21, P12): com 12 operadores os pesos adaptativos sao equivalentes a mistura de 33 avaliacoes e nenhuma terciaria (H127-H129) e significativa: {ok20}")
            if not ok20:
                falhas.append("U20")
    d23 = ler("analise_etapa23.csv")
    if d23 is not None:
        # U13 (Estudo 23): com a pontuacao fiel os pesos adaptativos continuam melhores que a uniforme e que a mistura de maior esforco em P21, e a pontuacao fiel nao difere da anterior
        h = lambda i: d23[d23.id.str.startswith(i + " ")].iloc[0]  # noqa: E731
        ok13 = bool(h("H154").dif_pp < 0 and h("H154").p_holm < 0.05 and h("H155").dif_pp < 0 and h("H155").p_holm < 0.05 and h("H157").p_holm >= 0.05 and h("H158").p_holm >= 0.05)
        print(f"U13 (Estudo 23): pontuacao fiel ainda melhor que a uniforme e que a mistura de maior esforco em P21 e sem diferenca da pontuacao anterior (P21 e P7): {ok13}")
        if not ok13:
            falhas.append("U13")
    d26 = ler("analise_etapa26.csv")
    if d26 is not None:
        # U15 (Estudo 26, replica em 98 instancias novas): RP - U, RP - S65 (primarios), RP - U nas X e nas sinteticas, Uq - U e as duas correlacoes com o numero de rotas sao significativamente
        # negativos (H181, H182, H184-H188, p ajustado de Holm abaixo de 0,05); HG - U tambem (H183, contra a expectativa do pre-registro)
        h = lambda i: d26[d26.id.str.startswith(i + " ")].iloc[0]  # noqa: E731
        ok15 = all(h(f"H{i}").dif_pp < 0 and h(f"H{i}").p_holm < 0.05 for i in range(181, 189))
        print(f"U15 (Estudo 26): a vantagem dos pesos adaptativos sobre a uniforme e sobre a mistura de maior esforco se repete nas 98 instancias novas, em cada conjunto, e acompanha o numero de rotas (H181-H188): {ok15}")
        if not ok15:
            falhas.append("U15")
    d27 = ler("analise_etapa27.csv")
    if d27 is not None:
        # U16 (Estudo 27, capacidade variada a leiaute fixo): a vantagem dos pesos adaptativos sobre a uniforme existe com muitas rotas (H190, r = 4) e a diferenca em diferencas entre
        # muitas e poucas rotas e significativamente negativa (H189); com poucas rotas (r = 25) a vantagem nao e significativa (exploratorio) e, em dois contrastes, o sinal e oposto
        h = lambda i: d27[d27.id.str.startswith(i + " ")].iloc[0]  # noqa: E731
        r25 = d27[d27.id == "RP-U@r25"].iloc[0]
        ok16 = bool(h("H189").dif_pp < 0 and h("H189").p_holm < 0.05 and h("H190").dif_pp < 0 and h("H190").p_holm < 0.05 and not (r25.dif_pp < 0 and r25.p_holm < 0.05) and r25.dif_pp > 0)
        print(f"U16 (Estudo 27): a vantagem dos pesos adaptativos existe com muitas rotas e a diferenca para poucas rotas e significativa; com poucas rotas nao ha vantagem (H189, H190): {ok16}")
        if not ok16:
            falhas.append("U16")
    d25 = ler("analise_etapa25.csv")
    if d25 is not None:
        # U19 (Estudo 25, deslocamentos em instancias com folga): com um quarto do orcamento o RP vence a uniforme e a mistura de 65 avaliacoes (H178, H180: dif < 0 e p ajustado < 0,05); com
        # record-to-record travel a vantagem nao e significativa (H177, H179)
        h = lambda i: d25[d25.id.str.startswith(i + " ")].iloc[0]  # noqa: E731
        ok19 = bool(all(h(i).dif_pp < 0 and h(i).p_holm < 0.05 for i in ("H178", "H180")) and all(h(i).p_holm >= 0.05 for i in ("H177", "H179")))
        print(f"U19 (Estudo 25): com um quarto do orcamento o RP vence a uniforme e a mistura e com record-to-record a vantagem nao e significativa (H177-H180): {ok19}")
        if not ok19:
            falhas.append("U19")
    d24 = ler("analise_etapa24.csv")
    if d24 is not None:
        # U18 (Estudo 24, outras familias de politica no conjunto de 21 operadores do CVRP, pontuacao fiel, sem ajuste): PM, EXP3, UCB1 e TS vencem a uniforme (H167-H170: dif < 0 e p ajustado < 0,05)
        # e a eficiencia-UCB e significativamente PIOR (H171: dif > 0 e p ajustado < 0,05)
        h = lambda i: d24[d24.id.str.startswith(i + " ")].iloc[0]  # noqa: E731
        ok18 = bool(all(h(f"H{i}").dif_pp < 0 and h(f"H{i}").p_holm < 0.05 for i in range(167, 171)) and h("H171").dif_pp > 0 and h("H171").p_holm < 0.05)
        print(f"U18 (Estudo 24): PM, EXP3, UCB1 e Thompson vencem a uniforme no conjunto de 21 operadores e a eficiencia-UCB e pior (H167-H171): {ok18}")
        if not ok18:
            falhas.append("U18")
    d28 = ler("analise_etapa28.csv")
    if d28 is not None:
        # U17 (Estudo 28, conjunto de 21 operadores no ALNS do CVRPTW): a mistura ajustada (33 e 65 avaliacoes) e significativamente melhor que os pesos adaptativos (H193 e H196: dif > 0 e p ajustado
        # < 0,05) e nem os pesos adaptativos (H195) nem o HG-UCB (H197) sao significativamente melhores que a uniforme: a excecao do conjunto grande do CVRP nao se repete com janelas de tempo
        h = lambda i: d28[d28.id.str.startswith(i + " ")].iloc[0]  # noqa: E731
        ok17 = bool(h("H193").dif_pp > 0 and h("H193").p_holm < 0.05 and h("H196").dif_pp > 0 and h("H196").p_holm < 0.05
                    and not (h("H195").dif_pp < 0 and h("H195").p_holm < 0.05) and not (h("H197").dif_pp < 0 and h("H197").p_holm < 0.05))
        print(f"U17 (Estudo 28): no CVRPTW com 21 operadores a mistura ajustada vence os pesos adaptativos (H193, H196) e estes e o HG-UCB nao vencem a uniforme (H195, H197): {ok17}")
        if not ok17:
            falhas.append("U17")
    d29 = ler("analise_etapa29.csv")
    if d29 is not None:
        # U21 (Estudo 29, CVRPTW com 21 operadores, mesmo esforco de ajuste): a mistura ajustada vence os pesos adaptativos ajustados (H199: dif > 0 e p ajustado < 0,05) e o HG-UCB (H203), e
        # nenhum dos dois e significativamente melhor que a uniforme (H200, H202)
        h = lambda i: d29[d29.id.str.startswith(i + " ")].iloc[0]  # noqa: E731
        ok21 = bool(h("H199").dif_pp > 0 and h("H199").p_holm < 0.05 and h("H203").dif_pp > 0 and h("H203").p_holm < 0.05
                    and not (h("H200").dif_pp < 0 and h("H200").p_holm < 0.05) and not (h("H202").dif_pp < 0 and h("H202").p_holm < 0.05))
        print(f"U21 (Estudo 29): no CVRPTW com 21 operadores a mistura ajustada vence os pesos adaptativos ajustados (H199) e o HG-UCB (H203), e nenhum dos dois vence a uniforme (H200, H202): {ok21}")
        if not ok21:
            falhas.append("U21")
    d30 = ler("analise_etapa30.csv")
    if d30 is not None:
        # U22 (Estudo 30, o que os pesos adaptativos acrescentam a uma faixa de remocao calibrada, CVRP com 21 operadores): os pesos nao superam significativamente a uniforme com a escala de q (H205),
        # superam a repeticao estatica da sua alocacao media (H207, no limite), a alocacao media nao acrescenta nada a escala (H208) e a correlacao do que o RP acrescenta com o numero de rotas nao e
        # significativa (H209); e a moderacao do ganho pelo numero de rotas existe na escala sozinha (Uq - U) e no RP - U e nao no RP - Uq (exploratorio pos hoc)
        h = lambda i: d30[d30.id.str.startswith(i + " ")].iloc[0]  # noqa: E731
        ex30 = ler("analise_etapa30_expl.csv")
        e = lambda c: ex30[ex30.contraste == c].iloc[0]  # noqa: E731
        ok22 = bool(not (h("H205").dif_pp < 0 and h("H205").p_holm < 0.05) and h("H207").dif_pp < 0 and h("H207").p_holm < 0.05
                    and not (h("H208").dif_pp < 0 and h("H208").p_holm < 0.05) and h("H209").p_holm >= 0.05
                    and all(e(c).rho_K < 0 and e(c).p_K < 0.05 for c in ("RP - U", "Uq - U", "SRPq - U")) and all(e(c).p_K >= 0.05 for c in ("RP - Uq", "SRPq - Uq", "RP - SRPq")))
        print(f"U22 (Estudo 30): com a escala de q os pesos nao superam a uniforme (H205), superam a repeticao estatica (H207) e a moderacao por K esta na escala (Uq - U) e nao no que o RP acrescenta: {ok22}")
        if not ok22:
            falhas.append("U22")
    d31 = ler("analise_etapa31.csv")
    if d31 is not None:
        # U23 (Estudo 31, clonagem de operadores, CVRP): com cada operador triplicado a mistura ajustada piora de forma significativa (H210: dif > 0 e p ajustado < 0,05), os pesos adaptativos nao mudam
        # (H211 equivalente), a mistura ainda vence a uniforme (H212) e os pesos vencem a mistura clonada (H213: dif < 0 e p ajustado < 0,05)
        h = lambda i: d31[d31.id.str.startswith(i + " ")].iloc[0]  # noqa: E731
        ok23 = bool(h("H210").dif_pp > 0 and h("H210").p_holm < 0.05 and bool(h("H211").equiv_010) and h("H212").dif_pp < 0 and h("H212").p_holm < 0.05
                    and h("H213").dif_pp < 0 and h("H213").p_holm < 0.05)
        print(f"U23 (Estudo 31): com os operadores clonados a mistura ajustada piora (H210), os pesos nao mudam (H211), a mistura ainda vence a uniforme (H212) e os pesos vencem a mistura clonada (H213): {ok23}")
        if not ok23:
            falhas.append("U23")
    d32 = ler("analise_etapa32.csv")
    if d32 is not None:
        # U24 (Estudo 32, replicas do ajustador): no CVRP os pesos vencem as duas misturas reajustadas (H214, H215: dif < 0 e p ajustado < 0,05) e nenhuma das tres misturas ajustadas vence a
        # uniforme; no CVRPTW nenhuma replica vence os pesos de forma significativa (H216, H217) e as duas sao significativamente piores que a mistura original
        h = lambda i: d32[d32.id.str.startswith(i + " ")].iloc[0]  # noqa: E731
        e = lambda bl, s: d32[(d32.bloco == bl) & (d32.id == s)].iloc[0]  # noqa: E731
        ok24 = bool(all(h(i).dif_pp < 0 and h(i).p_holm < 0.05 for i in ("H214", "H215")) and all(not (h(i).dif_pp < 0 and h(i).p_holm < 0.05) for i in ("H216", "H217"))
                    and all(not (e("cvrp", s).dif_pp < 0 and e("cvrp", s).p_holm < 0.05) for s in ("S33-U@P21", "S33r1-U@P21", "S33r2-U@P21"))
                    and all(e("tw", s).dif_pp > 0 and e("tw", s).p_holm < 0.05 for s in ("S33r1-S33@P21", "S33r2-S33@P21")))
        print(f"U24 (Estudo 32): no CVRP os pesos vencem as duas misturas reajustadas e nenhuma mistura vence a uniforme; no CVRPTW nenhuma replica vence os pesos e ambas sao piores que a original: {ok24}")
        if not ok24:
            falhas.append("U24")
    d33 = ler("analise_etapa33.csv")
    if d33 is not None:
        # U25 (Estudo 33, escada): nenhuma parte da escada e significativa depois de Holm (H218-H220); o PTC e o SRPit vencem a uniforme (H221, H222); o PTC e equivalente ao RP (H223);
        # a mistura por instancia (SRPi) nao e significativamente pior que o RP
        h = lambda i: d33[d33.id.str.startswith(i + " ")].iloc[0]  # noqa: E731
        e = lambda s: d33[d33.id == s].iloc[0]  # noqa: E731
        ok25 = bool(all(not h(i).signif_005 for i in ("H218", "H219", "H220")) and all(h(i).dif_pp < 0 and h(i).p_holm < 0.05 for i in ("H221", "H222"))
                    and bool(h("H223").equiv_010) and not (h("H220").dif_pp < 0 and h("H220").p_holm < 0.05) and h("H220").ic_lo < 0 < h("H220").ic_hi
                    and e("SRPi-U").dif_pp < e("RP-U").dif_pp + 0.1)
        print(f"U25 (Estudo 33): nenhuma parte da escada e significativa depois de Holm; PTC e SRPit vencem a uniforme; o PTC e equivalente ao RP; a realimentacao (RP - SRPit) tem IC com o zero: {ok25}")
        if not ok25:
            falhas.append("U25")
    d34, b34 = ler("analise_etapa34.csv"), ler("analise_etapa34_ber.csv")
    if d34 is not None and b34 is not None:
        # U26 (Estudo 34, BER): a BER dos pesos no nivel 1 esta em [1,15; 1,60], sem censura, com IC acima de 1; o IC de todos os bracos do nivel 1 fica acima de 1; com metade do orcamento
        # os pesos nao diferem de forma significativa da uniforme no orcamento inteiro (H227) e a BER em 0,5 nao tem IC acima de 2; o RP com o orcamento inteiro nao difere da uniforme com 1,5;
        # a vantagem persiste com o dobro do orcamento (H229); a BER em 2 tem mais de 5% de reamostras censuradas (H225 e H226 nao avaliaveis)
        h = lambda i: d34[d34.id.str.startswith(i + " ")].iloc[0]  # noqa: E731
        e = lambda s: d34[d34.id == s].iloc[0]  # noqa: E731
        bb = lambda a, n: b34[(b34.braco == a) & (b34.nivel == n)].iloc[0]  # noqa: E731
        n1 = b34[b34.nivel == 1.0]
        ok26 = bool(1.15 <= bb("RP", 1.0).ber <= 1.60 and bb("RP", 1.0).frac_cens_alto == 0 and bb("RP", 1.0).frac_cens_baixo == 0 and (n1.ic_lo > 1).all() and len(n1) == 8
                    and h("H227").p_holm >= 0.05 and bb("RP", 0.5).ic_lo < 2 and e("RP@1-U@1.5").p_bruto >= 0.05
                    and h("H229").dif_pp < 0 and h("H229").p_holm < 0.05 and bb("RP", 2.0).frac_cens_alto > 0.05)
        print(f"U26 (Estudo 34): BER dos pesos no nivel 1 em [1,15; 1,60] e todo IC do nivel 1 acima de 1; metade do orcamento empata com a uniforme inteira sem BER acima de 2; RP@1 empata com U@1,5; a vantagem persiste em 2x; BER em 2x censurada em mais de 5%: {ok26}")
        if not ok26:
            falhas.append("U26")
    d35, b35, x35 = ler("analise_etapa35.csv"), ler("analise_etapa35_ber.csv"), ler("analise_etapa35_extra.csv")
    if d35 is not None and b35 is not None and x35 is not None and b34 is not None:
        # U27 (Estudo 35, curva da uniforme ate 6x): a BER dos pesos em 2x deixa de ser censurada e tem IC abaixo de 2; as BER do nivel 1 nao mudam em relacao ao Estudo 34;
        # R tem IC95% abaixo de 1, mas R < 1 nao sobrevive a Holm (H231) e o IC90% nao cabe em [0,87; 1,15] (H230); RP@2 - U@4 e positivo com p bruto < 0,05 e Holm >= 0,05 (H232);
        # a uniforme melhora de 3x para 6x (H233); a curvatura nao e significativa; a uniforme com 6x vence o RP com 2x; a corda com 6x superestima a BER do nivel 1
        h = lambda i: d35[d35.id.str.startswith(i + " ")].iloc[0]  # noqa: E731
        e = lambda s: d35[d35.id == s].iloc[0]  # noqa: E731
        bb = lambda a, n: b35[(b35.braco == a) & (b35.nivel == n)].iloc[0]  # noqa: E731
        x = x35.iloc[0]
        n1_35 = b35[b35.nivel == 1.0].set_index("braco").ber
        n1_34 = b34[b34.nivel == 1.0].set_index("braco").ber
        r2 = bb("RP", 2.0)
        ok27 = bool(r2.frac_cens_alto == 0 and r2.frac_cens_baixo == 0 and r2.ic_hi < 2 and bb("RP", 0.5).frac_cens_baixo == 0 and bb("RP", 0.5).frac_cens_alto == 0
                    and len(n1_35) == 8 and (n1_35 - n1_34.reindex(n1_35.index)).abs().max() < 0.005
                    and x.R_ic_hi < 1 and x.p_lnR < 0.05 and h("H231").p_holm >= 0.05 and x.R_ic90_lo < 0.87
                    and h("H232").dif_pp > 0 and h("H232").p_bruto < 0.05 and h("H232").p_holm >= 0.05
                    and h("H233").dif_pp < 0 and h("H233").p_holm < 0.05 and e("curvatura U@1-2U@2+U@4").p_bruto >= 0.05
                    and e("RP@2-U@6").dif_pp > 0 and e("RP@2-U@6").p_holm < 0.05 and e("RP@2-U@3").p_bruto >= 0.05)
        print(f"U27 (Estudo 35): BER dos pesos em 2x sem censura e com IC abaixo de 2; nivel 1 igual ao do Estudo 34; R com IC95% abaixo de 1 mas sem Holm e sem equivalencia; RP@2 - U@4 so sem correcao; a uniforme melhora de 3x para 6x; curvatura n.s.; U@6 vence RP@2; RP@2 empata com U@3: {ok27}")
        if not ok27:
            falhas.append("U27")
    d36, b36, x36 = ler("analise_etapa36.csv"), ler("analise_etapa36_ber.csv"), ler("analise_etapa36_extra.csv")
    if d36 is not None and b36 is not None and x36 is not None and b35 is not None:
        # U28 (Estudo 36, os pesos com 4x o orcamento): RP@4 vence U@4 (H234, Holm), nas X novas tambem, nas sinteticas sozinhas nao; R4 com IC95% abaixo de 1 mas sem Holm (H235); Q sem
        # equivalencia (H236); U@8 - U@6 n.s. (H237); BER em 4x avaliavel (censura <= 5%); nivel 1 igual ao do Estudo 35; RP@4 empata com U@6; no Estudo 22 (21 X, 4x) a vantagem nao e detectada
        h = lambda i: d36[d36.id.str.startswith(i + " ")].iloc[0]  # noqa: E731
        e = lambda s: d36[d36.id == s].iloc[0]  # noqa: E731
        x = x36.iloc[0]
        n1_36 = b36[b36.nivel == 1.0].set_index("braco").ber
        n1_35b = b35[b35.nivel == 1.0].set_index("braco").ber
        r4 = b36[(b36.braco == "RP") & (b36.nivel == 4.0)].iloc[0]
        d22b = ler("analise_etapa22.csv")
        l22 = d22b[d22b.id.str.startswith("H144 ")].iloc[0]
        ok28 = bool(h("H234").dif_pp < 0 and h("H234").p_holm < 0.05 and e("RP@4-U@4@X_FRESH").p_bruto < 0.05 and e("RP@4-U@4@SYN_REP").p_bruto >= 0.05
                    and x.R4_ic_hi < 1 and h("H235").p_holm >= 0.05 and (x.Q_ic90_lo < 0.87 or x.Q_ic90_hi > 1.15)
                    and h("H237").p_holm >= 0.05 and max(r4.frac_cens_alto, r4.frac_cens_baixo) <= 0.05 and r4.ic_lo > 1
                    and len(n1_36) == 8 and (n1_36 - n1_35b.reindex(n1_36.index)).abs().max() < 0.005
                    and e("RP@4-U@6").p_bruto >= 0.05 and l22.n_inst == 21 and l22.p_bruto >= 0.05)
        print(f"U28 (Estudo 36): RP@4 vence U@4 nas 98 instancias (nas sinteticas sozinhas n.s.); R4 com IC95% abaixo de 1 mas sem Holm; Q sem equivalencia; U@8 - U@6 n.s.; BER em 4x avaliavel e acima de 1; nivel 1 igual ao do Estudo 35; RP@4 empata com U@6; nas 21 X do Estudo 22 n.s.: {ok28}")
        if not ok28:
            falhas.append("U28")
    d22 = ler("analise_etapa22.csv")
    if d22 is not None:
        # U14 (Estudo 22, implantacao do conjunto de 21 operadores): nenhum dos dez contrastes primarios e secundarios (RP - U e RP - S* em cinco regimes) e significativamente negativo
        # (H141-H150), e os tres terciarios (H151-H153) tambem nao sao significativos
        h = lambda i: d22[d22.id.str.startswith(i + " ")].iloc[0]  # noqa: E731
        ids = [f"H{141 + i}" for i in range(10)]
        ok14 = all(not (h(i).dif_pp < 0 and h(i).p_holm < 0.05) for i in ids) and all(h(f"H{i}").p_holm >= 0.05 for i in (151, 152, 153)) and len(d22[d22.id.str.match(r"H\d+ ")]) == 13
        print(f"U14 (Estudo 22): nenhum contraste de RP com U ou com a mistura de maior esforco e significativamente negativo em cls, short, longabc, longx e acc, e os terciarios nao sao significativos: {ok14}")
        if not ok14:
            falhas.append("U14")
    d1 = ler("analise_confirmatoria.csv")
    lit = d1[d1.a == "hgucb_literal"]
    print(f"U3: literal - normalizado: {[round(x, 2) for x in lit.dif_media_pp]} pp, derrotas do literal {list(lit.der_a)} de 74")
    if not (len(lit) == 2 and (lit.dif_media_pp > 0.5).all() and (lit.der_a == 74).all()):
        falhas.append("U3")
    d2, d3 = ler("analise_etapa2_confirmatoria.csv"), ler("analise_etapa3_confirmatoria.csv")
    estr = pd.concat([d2[d2.id.isin(["C1", "C2"])].dif_pp.abs(), d3[d3.id == "T1"].dif_pp.abs()])
    ok4 = bool((estr > 0.2).all()) and bool(d2[d2.id.isin(["C1", "C2", "C5", "C6"])].signif_005.all()) and bool(d3[d3.id == "T1"].signif_005.all())
    print(f"U4: efeitos estruturais (termino, ordem, conjunto) todos significativos e > 0,2pp: {ok4} (min |dif| termino/conjunto = {estr.min():.2f})")
    if not ok4:
        falhas.append("U4")
    print("AFIRMACOES UNIVERSAIS:", "OK" if not falhas else f"FALHAS {falhas}")
    sys.exit(1 if falhas else 0)


if __name__ == "__main__":
    main()
