import csv
import heapq
import json
import math
import os
import platform
import random
import re
import subprocess
import time
from collections import deque

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
import pulp

# Trabalho Pratico - Otimizacao 1 (CEFET-MG, Campus II, DECOM)
# Prof. Flavio Vinicius Cruzeiro Martins
# Autores: Marcelo Faria Moreira (20223007135), Gustavo Alcantara do Nascimento (20233007587)
# Problema: Posicionamento e Cobertura em Redes de Sensores Sem Fio (RSSF)
# Modelo PLI baseado em formulacoes de fluxo para cobertura e conectividade
#   (Nakamura et al., 2005; Fonseca et al., SBPO 2022)
# Meta-heuristica: GRASP (Feo & Resende, 1989, 1995; Silva et al., SBPO 2019; Morais et al., SBPO 2021)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTADOS_DIR = os.path.join(BASE_DIR, "resultados")
LOGS_DIR = os.path.join(RESULTADOS_DIR, "logs")


def gerar_instancia(n, lado=None, rho=0.01, r_sensor=18.0, r_com=25.0, seed=42):
    """Gera instancia sintetica de RSSF com densidade espacial constante rho (nos/m^2)."""
    if lado is None:
        lado = round(math.sqrt(n / rho), 1)

    random.seed(seed)
    np.random.seed(seed)

    margem = min(5.0, lado * 0.05)
    pontos = []
    for _ in range(n):
        x = round(random.uniform(margem, lado - margem), 2)
        y = round(random.uniform(margem, lado - margem), 2)
        pontos.append((x, y))

    sink = (lado / 2.0, lado / 2.0)
    custos = [round(random.uniform(100.0, 250.0), 1) for _ in range(n)]

    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            dist[i, j] = math.hypot(pontos[i][0] - pontos[j][0], pontos[i][1] - pontos[j][1])

    dist_sink = [math.hypot(p[0] - sink[0], p[1] - sink[1]) for p in pontos]

    cob = np.zeros((n, n), dtype=int)
    adj = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(n):
            if dist[i, j] <= r_sensor:
                cob[i, j] = 1
            if i != j and dist[i, j] <= r_com:
                adj[i, j] = 1

    return {
        "n": n,
        "lado": lado,
        "rs": r_sensor,
        "rc": r_com,
        "pontos": pontos,
        "sink": sink,
        "custos": custos,
        "dist": dist,
        "dist_sink": dist_sink,
        "cob": cob,
        "adj": adj,
    }


def _construir_modelo_pli(inst, relaxado=False):
    n = inst["n"]
    custos = inst["custos"]
    cob = inst["cob"]
    adj = inst["adj"]
    dist_sink = inst["dist_sink"]
    rc = inst["rc"]

    nome_mod = "RSSF_RL" if relaxado else "RSSF_PLI"
    prob = pulp.LpProblem(nome_mod, pulp.LpMinimize)

    cat_x = pulp.LpContinuous if relaxado else pulp.LpBinary
    x = {i: pulp.LpVariable(f"x_{i}", lowBound=0, upBound=1, cat=cat_x) for i in range(n)}

    arcos = [(i, j) for i in range(n) for j in range(n) if adj[i, j] == 1]
    f = {(i, j): pulp.LpVariable(f"f_{i}_{j}", lowBound=0, upBound=n, cat=pulp.LpContinuous) for (i, j) in arcos}
    f_sink = {i: pulp.LpVariable(f"fs_{i}", lowBound=0, upBound=n, cat=pulp.LpContinuous) for i in range(n)}

    # FO: minimizar custo total de instalacao dos sensores
    prob += pulp.lpSum([custos[i] * x[i] for i in range(n)])

    # Cobertura: todo ponto alvo j deve ser coberto por pelo menos 1 sensor ativo
    for j in range(n):
        prob += pulp.lpSum([cob[i, j] * x[i] for i in range(n)]) >= 1

    # Conectividade: conservacao de fluxo em direcao ao sink
    for i in range(n):
        out_viz = pulp.lpSum([f[i, j] for j in range(n) if adj[i, j] == 1])
        out_sink = f_sink[i] if dist_sink[i] <= rc * 1.5 else 0
        in_viz = pulp.lpSum([f[j, i] for j in range(n) if adj[j, i] == 1])
        prob += (out_viz + out_sink - in_viz) == x[i]

    # Ativacao de arcos de comunicacao apenas para sensores instalados
    for (i, j) in arcos:
        prob += f[i, j] <= n * x[j]

    for i in range(n):
        if dist_sink[i] <= rc * 1.5:
            prob += f_sink[i] <= n * x[i]

    return prob, x, len(arcos)


def _extrair_metricas_cbc(log_path):
    """Faz o parsing do log bruto do solver CBC."""
    info = {
        "result_cbc": "Unknown",
        "obj": None,
        "lower_bound": None,
        "nos_bb": 0,
        "iteracoes": 0,
        "cpu_time": None,
        "wall_time": None,
    }
    if not os.path.exists(log_path):
        return info

    with open(log_path, "r", encoding="utf-8", errors="ignore") as fh:
        texto = fh.read()

    m = re.search(r"Result - (.+)", texto)
    if m:
        info["result_cbc"] = m.group(1).strip()

    m = re.search(r"Objective value:\s*([0-9.eE+-]+)", texto)
    if m:
        info["obj"] = float(m.group(1))

    m = re.search(r"Lower bound:\s*([0-9.eE+-]+)", texto)
    if m:
        info["lower_bound"] = float(m.group(1))

    m = re.search(r"Enumerated nodes:\s*(\d+)", texto)
    if m:
        info["nos_bb"] = int(m.group(1))

    m = re.search(r"Total iterations:\s*(\d+)", texto)
    if m:
        info["iteracoes"] = int(m.group(1))

    m = re.search(r"Time \(CPU seconds\):\s*([0-9.eE+-]+)", texto)
    if m:
        info["cpu_time"] = float(m.group(1))

    m = re.search(r"Time \(Wallclock seconds\):\s*([0-9.eE+-]+)", texto)
    if m:
        info["wall_time"] = float(m.group(1))

    return info


def resolver_pli(inst, timeout=3600, log_path=None):
    # 1) Relaxacao Linear (LP) para obter Z_RL exato
    prob_rl, _, n_arcos = _construir_modelo_pli(inst, relaxado=True)
    prob_rl.solve(pulp.PULP_CBC_CMD(msg=False))
    z_rl = round(float(pulp.value(prob_rl.objective)), 4) if prob_rl.objective.value() is not None else None

    # 2) Modelo PLI completo com limite de tempo e gravacao do log do CBC
    prob, x, _ = _construir_modelo_pli(inst, relaxado=False)
    n_vars = len(prob.variables())
    n_rest = len(prob.constraints)

    t0 = time.time()
    solver_kwargs = {"timeLimit": timeout, "msg": False}
    if log_path is not None:
        solver_kwargs["logPath"] = log_path
    solver = pulp.PULP_CBC_CMD(**solver_kwargs)
    status_code = prob.solve(solver)
    tempo = time.time() - t0

    cbc_info = _extrair_metricas_cbc(log_path) if log_path else {}
    result_cbc = cbc_info.get("result_cbc", "")

    if "Optimal solution found" in result_cbc:
        status = "Optimal"
    elif "Stopped on time limit" in result_cbc:
        status = "TimeLimit"
    else:
        status = pulp.LpStatus[status_code]

    custo = None
    selecionados = []
    if cbc_info.get("obj") is not None:
        custo = round(cbc_info["obj"], 2)
        selecionados = [i for i in range(inst["n"]) if pulp.value(x[i]) is not None and pulp.value(x[i]) > 0.5]
    elif status == "Optimal" and prob.objective is not None and prob.objective.value() is not None:
        custo = round(float(pulp.value(prob.objective)), 2)
        selecionados = [i for i in range(inst["n"]) if pulp.value(x[i]) is not None and pulp.value(x[i]) > 0.5]

    if status == "Optimal" and custo is not None:
        lower_bound = custo
        gap_final = 0.0
    else:
        lower_bound = round(cbc_info["lower_bound"], 4) if cbc_info.get("lower_bound") is not None else z_rl
        if custo is not None and lower_bound is not None and custo > 0:
            gap_final = round(((custo - lower_bound) / custo) * 100.0, 2)
        else:
            gap_final = None

    if custo is not None and z_rl is not None and custo > 0:
        gap_rl = round(((custo - z_rl) / custo) * 100.0, 2)
    else:
        gap_rl = None

    return {
        "status": status,
        "custo": custo,
        "z_rl": round(z_rl, 2) if z_rl is not None else None,
        "lower_bound": round(lower_bound, 2) if lower_bound is not None else None,
        "gap_rl": gap_rl,
        "gap_final": gap_final,
        "iteracoes": cbc_info.get("iteracoes", 0),
        "nos_bb": cbc_info.get("nos_bb", 0),
        "tempo": round(tempo, 4),
        "sensores": selecionados,
        "n_arcos": n_arcos,
        "n_vars": n_vars,
        "n_rest": n_rest,
    }


def verificar_conectividade(sol, inst):
    """Verifica via busca em largura se todos os sensores ativos alcancam o sink."""
    sol = set(sol)
    if not sol:
        return False
    adj = inst["adj"]
    dist_sink = inst["dist_sink"]
    rc = inst["rc"]

    fila = deque([i for i in sol if dist_sink[i] <= rc * 1.5])
    visitados = set(fila)
    while fila:
        u = fila.popleft()
        for v in sol:
            if v not in visitados and adj[v, u] == 1:
                visitados.add(v)
                fila.append(v)
    return len(visitados) == len(sol)


def reparar_conectividade(sol, inst):
    """Adiciona nos de retransmissao de menor custo (Dijkstra) ate conectar toda a solucao ao sink."""
    sol = set(sol)
    n = inst["n"]
    adj = inst["adj"]
    custos = inst["custos"]
    dist_sink = inst["dist_sink"]
    rc = inst["rc"]

    if not any(dist_sink[i] <= rc * 1.5 for i in sol):
        alcancaveis = [i for i in range(n) if dist_sink[i] <= rc * 1.5]
        if alcancaveis:
            sol.add(min(alcancaveis, key=lambda k: custos[k]))
        else:
            sol.add(min(range(n), key=lambda k: dist_sink[k]))

    while True:
        fila = deque([i for i in sol if dist_sink[i] <= rc * 1.5])
        conectados = set(fila)
        while fila:
            u = fila.popleft()
            for v in sol:
                if v not in conectados and adj[v, u] == 1:
                    conectados.add(v)
                    fila.append(v)

        desconectados = sol - conectados
        if not desconectados:
            break

        dist_c = [float("inf")] * n
        prev = [-1] * n
        pq = []
        for c in conectados:
            dist_c[c] = 0.0
            heapq.heappush(pq, (0.0, c))

        alvo = None
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist_c[u]:
                continue
            if u in desconectados:
                alvo = u
                break
            for v in range(n):
                if adj[u, v] == 1:
                    w = 0.0 if v in sol else custos[v]
                    nd = d + w
                    if nd < dist_c[v]:
                        dist_c[v] = nd
                        prev[v] = u
                        heapq.heappush(pq, (nd, v))

        if alvo is None:
            break
        curr = alvo
        while curr != -1 and curr not in conectados:
            sol.add(curr)
            curr = prev[curr]

    return sol


def busca_local(sol, inst):
    """Refinamento: remove sensores redundantes (em ordem decrescente de custo) preservando cobertura e conectividade."""
    n = inst["n"]
    cob = inst["cob"]
    custos = inst["custos"]
    sol_refinada = set(sol)

    for u in sorted(list(sol_refinada), key=lambda k: custos[k], reverse=True):
        resto = sol_refinada - {u}
        cobertura = set()
        for v in resto:
            cobertura.update(np.where(cob[v] == 1)[0])
        if len(cobertura) == n and verificar_conectividade(resto, inst):
            sol_refinada.remove(u)

    return sol_refinada


def construcao_grasp(inst, alpha=0.3):
    """Construcao gulosa aleatorizada com lista restrita de candidatos (LRC) e reparo de conectividade."""
    n = inst["n"]
    custos = inst["custos"]
    cob = inst["cob"]

    descobertos = set(range(n))
    sol = set()

    while descobertos:
        candidatos = []
        for i in range(n):
            if i in sol:
                continue
            cobertos = set(np.where(cob[i] == 1)[0])
            ganho = len(cobertos & descobertos)
            if ganho > 0:
                ratio = ganho / custos[i]
                candidatos.append((i, ratio))

        if not candidatos:
            restantes = [i for i in range(n) if i not in sol]
            sol.add(min(restantes, key=lambda k: custos[k]))
            break

        candidatos.sort(key=lambda item: item[1], reverse=True)
        r_max = candidatos[0][1]
        r_min = candidatos[-1][1]
        limite = r_max - alpha * (r_max - r_min)

        lrc = [item[0] for item in candidatos if item[1] >= limite]
        escolhido = random.choice(lrc)

        sol.add(escolhido)
        descobertos -= set(np.where(cob[escolhido] == 1)[0])

    sol = reparar_conectividade(sol, inst)
    return sol


def resolver_grasp(inst, max_iter=30, alpha=0.3, seed=1000):
    random.seed(seed)
    custos = inst["custos"]
    t0 = time.time()

    melhor_sol = None
    melhor_custo = float("inf")

    for _ in range(max_iter):
        sol_inicial = construcao_grasp(inst, alpha=alpha)
        sol_ref = busca_local(sol_inicial, inst)
        custo = sum(custos[i] for i in sol_ref)

        if custo < melhor_custo:
            melhor_custo = custo
            melhor_sol = sol_ref

    tempo = time.time() - t0
    return {
        "custo": round(melhor_custo, 2),
        "tempo": round(tempo, 4),
        "sensores": sorted(list(melhor_sol)) if melhor_sol else [],
        "viavel": verificar_conectividade(melhor_sol, inst) if melhor_sol else False,
    }


def coletar_ambiente():
    """Coleta especificacoes reais do hardware e versoes das bibliotecas."""
    cpu_model = platform.processor()
    try:
        out = subprocess.check_output("lscpu", text=True)
        for line in out.splitlines():
            if "Model name:" in line:
                cpu_model = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass

    ram_gb = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    ram_gb = round(kb / (1024 * 1024), 1)
                    break
    except Exception:
        pass

    cbc_version = "CBC (via PuLP)"
    try:
        cbc_path = pulp.PULP_CBC_CMD().path
        out = subprocess.check_output([cbc_path, "-?"], stderr=subprocess.STDOUT, text=True)
        for line in out.splitlines():
            if "Version:" in line:
                cbc_version = line.strip()
                break
    except Exception:
        pass

    env = {
        "cpu": cpu_model,
        "cpu_cores_logical": os.cpu_count(),
        "ram_gb": ram_gb,
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "pulp": pulp.__version__,
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "cbc": cbc_version,
    }
    with open(os.path.join(RESULTADOS_DIR, "ambiente.json"), "w", encoding="utf-8") as fh:
        json.dump(env, fh, indent=2, ensure_ascii=False)
    return env


def salvar_csv(dados, arquivo=None):
    if arquivo is None:
        arquivo = os.path.join(RESULTADOS_DIR, "resultados_experimentos.csv")
    campos = [
        "instancia", "n", "lado", "n_arcos", "n_vars", "n_rest",
        "status_pli", "t_pli", "z_rl", "lower_bound", "c_pli", "n_sens_pli",
        "gap_rl", "gap_final", "iteracoes", "nos_bb",
        "t_grasp", "c_grasp", "n_sens_grasp", "grasp_viavel", "gap_grasp_pli",
    ]
    with open(arquivo, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campos)
        writer.writeheader()
        writer.writerows(dados)
    print(f"\nTabela exportada em: {arquivo}", flush=True)


def salvar_topologia(inst, sens_pli, sens_grasp, arquivo=None):
    """Gera ilustracao comparativa da topologia PLI vs GRASP para uma instancia representativa."""
    if arquivo is None:
        arquivo = os.path.join(RESULTADOS_DIR, "grafico_topologia.png")

    pontos = inst["pontos"]
    sink = inst["sink"]
    lado = inst["lado"]
    rs = inst["rs"]
    rc = inst["rc"]
    adj = inst["adj"]
    dist_sink = inst["dist_sink"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    paineis = [
        (axes[0], sens_pli, f"Solução Ótima PLI ({len(sens_pli)} sensores)"),
        (axes[1], sens_grasp, f"Solução GRASP ({len(sens_grasp)} sensores)"),
    ]

    for ax, sensores, titulo in paineis:
        s_set = set(sensores)
        # Raios de sensoriamento
        for idx in sensores:
            px, py = pontos[idx]
            circ = Circle((px, py), rs, facecolor="#3b82f6", edgecolor="#1d4ed8", alpha=0.14, lw=0.9)
            ax.add_patch(circ)

        # Enlaces de comunicacao entre sensores ativos e sink
        for u in sensores:
            for v in sensores:
                if u < v and adj[u, v] == 1:
                    ax.plot(
                        [pontos[u][0], pontos[v][0]],
                        [pontos[u][1], pontos[v][1]],
                        color="#10b981", lw=1.1, alpha=0.75, zorder=2,
                    )
            if dist_sink[u] <= rc * 1.5:
                ax.plot(
                    [pontos[u][0], sink[0]],
                    [pontos[u][1], sink[1]],
                    color="#f59e0b", lw=1.3, ls="--", alpha=0.85, zorder=2,
                )

        # Pontos alvo nao selecionados
        xs_out = [pontos[i][0] for i in range(inst["n"]) if i not in s_set]
        ys_out = [pontos[i][1] for i in range(inst["n"]) if i not in s_set]
        ax.scatter(xs_out, ys_out, c="#64748b", s=20, label="Pontos-alvo", zorder=3)

        # Sensores ativos
        xs_in = [pontos[i][0] for i in sensores]
        ys_in = [pontos[i][1] for i in sensores]
        ax.scatter(xs_in, ys_in, c="#1d4ed8", s=65, marker="^", edgecolors="black", lw=0.6, label="Sensores ativos", zorder=4)

        # Sink central
        ax.scatter([sink[0]], [sink[1]], c="#dc2626", s=130, marker="*", edgecolors="black", lw=0.7, label="Estação-base (Sink)", zorder=5)

        ax.set_xlim(0, lado)
        ax.set_ylim(0, lado)
        ax.set_aspect("equal")
        ax.set_xlabel("Coordenada X (m)")
        ax.set_ylabel("Coordenada Y (m)")
        ax.set_title(titulo, fontsize=11, fontweight="bold")
        ax.grid(True, ls=":", alpha=0.5)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

    plt.tight_layout()
    plt.savefig(arquivo, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Topologia salva em: {arquivo}", flush=True)


def salvar_graficos(dados):
    ns = [d["n"] for d in dados]
    t_pli = [d["t_pli"] for d in dados]
    t_grasp = [d["t_grasp"] for d in dados]
    gaps = [d["gap_grasp_pli"] for d in dados if d["gap_grasp_pli"] is not None]
    ns_gap = [d["n"] for d in dados if d["gap_grasp_pli"] is not None]
    gaps_rl = [d["gap_rl"] for d in dados if d["gap_rl"] is not None]
    ns_rl = [d["n"] for d in dados if d["gap_rl"] is not None]

    # 1) Grafico individual: Tempo de execucao (Escala Log)
    fig1, ax1 = plt.subplots(figsize=(7.5, 4.6))
    ax1.plot(ns, t_pli, "r-o", lw=2, markersize=6, label="PLI (Solver CBC)")
    ax1.plot(ns, t_grasp, "b--s", lw=2, markersize=6, label="GRASP (30 iterações)")
    ax1.axhline(3600.0, color="#6b7280", linestyle="-.", lw=1.2, label="Limite de tempo (3600 s)")
    ax1.set_yscale("log")
    ax1.set_xlabel("Tamanho da Instância (N pontos)", fontsize=10)
    ax1.set_ylabel("Tempo de Execução (s) [Escala Log]", fontsize=10)
    ax1.set_title("Tempo Computacional: Modelo PLI (CBC) vs. Meta-heurística GRASP", fontsize=11, fontweight="bold")
    ax1.grid(True, which="both", ls=":", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTADOS_DIR, "grafico_tempo.png"), dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # 2) Grafico individual: GAP GRASP vs PLI e GAP de Relaxacao Linear
    fig2, ax2 = plt.subplots(figsize=(7.5, 4.6))
    ax2.plot(ns_gap, gaps, "g-^", lw=2, markersize=7, label="GAP GRASP vs. PLI (%)")
    ax2.plot(ns_rl, gaps_rl, "m:D", lw=1.8, markersize=5.5, label="GAP de Relaxação Linear (%)")
    ax2.axhline(0, color="gray", linestyle="--", lw=1.0)
    for x_v, y_v in zip(ns_gap, gaps):
        ax2.annotate(f"{y_v:+.1f}%", (x_v, y_v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#15803d")
    ax2.set_xlabel("Tamanho da Instância (N pontos)", fontsize=10)
    ax2.set_ylabel("Desvio Percentual (%)", fontsize=10)
    ax2.set_title("Qualidade das Soluções (GAP GRASP vs. PLI) e GAP de Relaxação Linear", fontsize=11, fontweight="bold")
    ax2.grid(True, ls=":", alpha=0.6)
    ax2.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTADOS_DIR, "grafico_gap.png"), dpi=300, bbox_inches="tight")
    plt.close(fig2)

    # 3) Grafico combinado (compatibilidade)
    fig3, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    ax_l.plot(ns, t_pli, "r-o", lw=1.8, label="PLI (Solver CBC)")
    ax_l.plot(ns, t_grasp, "b--s", lw=1.8, label="GRASP")
    ax_l.axhline(3600.0, color="#6b7280", linestyle="-.", lw=1.0, label="Limite (3600 s)")
    ax_l.set_yscale("log")
    ax_l.set_xlabel("Tamanho da Instância (N)")
    ax_l.set_ylabel("Tempo (s) [Escala Log]")
    ax_l.set_title("Comparativo de Tempo de Execução")
    ax_l.grid(True, which="both", ls=":", alpha=0.6)
    ax_l.legend(fontsize=8.5)

    ax_r.plot(ns_gap, gaps, "g-^", lw=1.8, label="GAP GRASP vs. PLI (%)")
    ax_r.axhline(0, color="gray", linestyle=":")
    ax_r.set_xlabel("Tamanho da Instância (N)")
    ax_r.set_ylabel("GAP (%)")
    ax_r.set_title("Qualidade das Soluções (GAP %)")
    ax_r.grid(True, ls=":", alpha=0.6)
    ax_r.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTADOS_DIR, "grafico_comparativo.png"), dpi=300, bbox_inches="tight")
    plt.close(fig3)
    print("Graficos salvos em: resultados/grafico_tempo.png, grafico_gap.png, grafico_comparativo.png", flush=True)


def rodar_bateria_testes(timeout_pli=3600):
    os.makedirs(LOGS_DIR, exist_ok=True)
    env = coletar_ambiente()
    print(f"Ambiente: {env['cpu']} | RAM: {env['ram_gb']} GB | Python {env['python']} | PuLP {env['pulp']} | {env['cbc']}\n", flush=True)

    # Progressao com densidade constante (rho=0.01 nos/m^2, r_sensor=18m, r_com=25m)
    # Executa sequencialmente ate que uma instancia atinja o limite de 60 minutos (3600s) sem provar otimalidade.
    tamanhos = [15, 25, 40, 60, 80, 100, 110, 130, 150, 180]
    dados = []
    timeouts_atingidos = 0

    header = (
        f"{'Inst':<8} | {'N':>3} | {'L':>5} | {'Status':<9} | {'T_PLI(s)':>9} | {'Z_RL':>8} | "
        f"{'C_PLI':>8} | {'GapRL%':>6} | {'GapF%':>6} | {'Nos':>7} | {'Iters':>9} | "
        f"{'T_GR(s)':>7} | {'C_GR':>8} | {'GAP%':>7}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    for n in tamanhos:
        nome = f"rssf_{n:03d}"
        inst = gerar_instancia(n, rho=0.01, r_sensor=18.0, r_com=25.0, seed=42 + n)
        log_path = os.path.join(LOGS_DIR, f"cbc_{nome}.txt")

        sol_pli = resolver_pli(inst, timeout=timeout_pli, log_path=log_path)
        sol_grasp = resolver_grasp(inst, max_iter=30, alpha=0.3, seed=1000 + n)

        c_pli = sol_pli["custo"]
        c_gr = sol_grasp["custo"]

        if c_pli and c_pli > 0:
            gap_gp = round(((c_gr - c_pli) / c_pli) * 100.0, 2)
            gap_txt = f"{gap_gp:+.2f}%"
        else:
            gap_gp = None
            gap_txt = "N/A"

        grl_txt = f"{sol_pli['gap_rl']:.2f}" if sol_pli["gap_rl"] is not None else "N/A"
        gf_txt = f"{sol_pli['gap_final']:.2f}" if sol_pli["gap_final"] is not None else "N/A"
        print(
            f"{nome:<8} | {n:>3} | {inst['lado']:>5.1f} | {sol_pli['status']:<9} | {sol_pli['tempo']:>9.2f} | "
            f"{str(sol_pli['z_rl']):>8} | {str(c_pli):>8} | {grl_txt:>6} | {gf_txt:>6} | "
            f"{sol_pli['nos_bb']:>7d} | {sol_pli['iteracoes']:>9d} | "
            f"{sol_grasp['tempo']:>7.4f} | {c_gr:>8.2f} | {gap_txt:>7}",
            flush=True,
        )

        dados.append({
            "instancia": nome,
            "n": n,
            "lado": inst["lado"],
            "n_arcos": sol_pli["n_arcos"],
            "n_vars": sol_pli["n_vars"],
            "n_rest": sol_pli["n_rest"],
            "status_pli": sol_pli["status"],
            "t_pli": sol_pli["tempo"],
            "z_rl": sol_pli["z_rl"],
            "lower_bound": sol_pli["lower_bound"],
            "c_pli": c_pli,
            "n_sens_pli": len(sol_pli["sensores"]),
            "gap_rl": sol_pli["gap_rl"],
            "gap_final": sol_pli["gap_final"],
            "iteracoes": sol_pli["iteracoes"],
            "nos_bb": sol_pli["nos_bb"],
            "t_grasp": sol_grasp["tempo"],
            "c_grasp": c_gr,
            "n_sens_grasp": len(sol_grasp["sensores"]),
            "grasp_viavel": sol_grasp["viavel"],
            "gap_grasp_pli": gap_gp,
        })

        # Salva CSV incrementalmente a cada instancia concluida
        salvar_csv(dados)

        # Salva grafico de topologia para a instancia representativa N=80
        if n == 80 and sol_pli["sensores"]:
            salvar_topologia(inst, sol_pli["sensores"], sol_grasp["sensores"])

        if sol_pli["status"] == "TimeLimit":
            timeouts_atingidos += 1
            if timeouts_atingidos >= 1:
                print(f"\nLimite de {timeout_pli}s atingido em {nome} sem prova de otimalidade. Encerrando bateria.", flush=True)
                break

    salvar_graficos(dados)
    return dados


if __name__ == "__main__":
    rodar_bateria_testes(timeout_pli=3600)
