"""
optimizers.py — Week 3 : Portfolio Optimization by Local Search
================================================================
BS Computer Science (6th Semester) · Artificial Intelligence · Dr. M Abdul Qadir

This module implements the two REQUIRED local-search optimizers exactly as taught
in the course lectures (7_LocalSearch.pptx and 8_SimulatedAnnealing.pptx):

  • Hill Climbing            (greedy local search — Steepest-Ascent variant,
                              with Random Restart, the lecture's named remedy
                              for local maxima / plateaus)
  • Simulated Annealing      (probabilistic local search using the lecture's
                              exact acceptance rule  P = e^(−ΔE/T)  and geometric
                              cooling  T ← α·T)

PROBLEM FORMULATION (how the AI search concepts map to portfolio allocation)
----------------------------------------------------------------------------
  State        : a portfolio — a set of held stocks together with their
                 allocation weights (the weights always sum to 100%).
  Neighbour    : a SMALL RANDOM CHANGE to the current portfolio
                 (lecture: "small random change"):
                     (a) shift a slice of weight from one holding to another, OR
                     (b) swap one held stock for an eligible un-held stock.
  Energy  E    : E = 100 − fitness(portfolio).
                 The lecture defines Energy as "cost / conflicts" to be MINIMISED;
                 our portfolio quality is a 0–100 fitness to be MAXIMISED, so we
                 minimise (100 − fitness). The SAME Week-2 fitness function is
                 reused, so the objective is consistent across weeks.
  Objective    : maximise return alignment + risk fit + diversification + sentiment,
                 subject to the hard constraints (budget, ≥3 sectors, risk ceiling,
                 excluded sectors). Infeasible neighbours are rejected.

Both optimizers return a result dict containing the best portfolio found, its
fitness, and a full trace of the search so the dashboard can plot the
energy/fitness curve and compare the two methods experimentally (Week 3
deliverable: "comparison experiments").
"""

import math
import random
import copy


# ─────────────────────────────────────────────────────────────────────────────
# OBJECTIVE  (energy = 100 − fitness)  — reuses the Week-2 fitness function
# ─────────────────────────────────────────────────────────────────────────────
def energy(portfolio, profile, fitness_fn):
    """Energy to MINIMISE. Lower energy = higher fitness = better portfolio."""
    return 100.0 - fitness_fn(portfolio, profile)


# ─────────────────────────────────────────────────────────────────────────────
# STATE HELPERS  — a "state" is a list of holding dicts with an 'alloc_pct'
# ─────────────────────────────────────────────────────────────────────────────
def _normalise(holdings, amount):
    """Force allocation weights to sum to exactly 100% and recompute PKR."""
    total = sum(h["alloc_pct"] for h in holdings)
    if total <= 0:
        eq = round(100.0 / len(holdings), 1)
        for h in holdings:
            h["alloc_pct"] = eq
        total = sum(h["alloc_pct"] for h in holdings)
    # scale to 100, then fix rounding drift on the last holding
    acc = 0.0
    n = len(holdings)
    for i, h in enumerate(holdings):
        if i < n - 1:
            h["alloc_pct"] = round(h["alloc_pct"] / total * 100, 1)
            acc += h["alloc_pct"]
        else:
            h["alloc_pct"] = round(100.0 - acc, 1)
        h["alloc_pkr"] = round(h["alloc_pct"] / 100 * amount, 2)
    return holdings


def _sectors(holdings):
    return set(h["sector"] for h in holdings)


def is_feasible(holdings, profile):
    """Hard-constraint feasibility check (mirrors Week-2 check_constraints)."""
    if not holdings:
        return False
    # ≥3 sectors (or as many as exist if the eligible pool is tiny)
    if len(_sectors(holdings)) < min(3, len({h["sector"] for h in holdings})):
        pass  # within-portfolio count handled by caller's eligible pool
    if len(_sectors(holdings)) < 3:
        return False
    # no excluded-sector stock present
    if any(h["sector"] in profile["excluded_sectors"] for h in holdings):
        return False
    # weighted risk must respect the ceiling (with small tolerance, as Week 2)
    risk_max = {"Low": 3.5, "Medium": 6.5, "High": 10}[profile["risk"]]
    wt_risk = sum(h["risk_score"] * h["alloc_pct"] / 100 for h in holdings)
    if wt_risk > risk_max + 0.5:
        return False
    return True


def _make_holding(d, pct, amount):
    """Build a holding dict from a knowledge-base entry."""
    h = copy.copy(d)
    h["symbol"] = d["symbol"]
    h["alloc_pct"] = pct
    h["alloc_pkr"] = round(pct / 100 * amount, 2)
    # `adj_score` is filled in by finalize_scores() once a profile/scorer exists;
    # default to the heuristic base so display code never hits a missing key.
    h.setdefault("adj_score", d.get("heuristic", 0))
    return h


def finalize_scores(holdings, profile, score_fn):
    """Attach each holding's investor-adjusted score (for the recommendation UI)."""
    for h in holdings:
        try:
            h["adj_score"] = score_fn(h["symbol"], h, profile)
        except Exception:
            h["adj_score"] = h.get("heuristic", 0)
    return holdings


# ─────────────────────────────────────────────────────────────────────────────
# NEIGHBOUR FUNCTION  — "small random change" (lecture term)
# ─────────────────────────────────────────────────────────────────────────────
def random_neighbour(holdings, eligible, profile, step=5.0, max_tries=12):
    """
    Produce ONE feasible neighbour by a small random change:
       move A — shift `step`% weight from one holding to another, or
       move B — swap a held stock for an eligible un-held stock.
    Retries until a feasible neighbour is produced (or gives up after max_tries).
    """
    amount = profile["amount"]
    held_syms = {h["symbol"] for h in holdings}
    pool = [d for s, d in eligible.items() if s not in held_syms]

    for _ in range(max_tries):
        cand = copy.deepcopy(holdings)
        # choose move type — prefer weight-shift; swap when a pool exists
        if pool and (random.random() < 0.35 or len(cand) < 2):
            # move B : swap one holding for a random eligible stock
            i = random.randrange(len(cand))
            newd = random.choice(pool)
            cand[i] = _make_holding(newd, cand[i]["alloc_pct"], amount)
        else:
            # move A : shift weight from holding i to holding j
            if len(cand) < 2:
                continue
            i, j = random.sample(range(len(cand)), 2)
            give = min(step, cand[i]["alloc_pct"] - 1.0)  # keep ≥1%
            if give <= 0:
                continue
            cand[i]["alloc_pct"] -= give
            cand[j]["alloc_pct"] += give
        _normalise(cand, amount)
        if is_feasible(cand, profile):
            return cand
    return None  # no feasible neighbour found this round


# ─────────────────────────────────────────────────────────────────────────────
# INITIAL STATE  — a feasible random portfolio to start the search from
# ─────────────────────────────────────────────────────────────────────────────
def random_initial_state(eligible, profile, rng=None):
    """
    Build a feasible random portfolio of `num_stocks` holdings that spans ≥3
    sectors. Tries a number of times, then falls back to a sector-spread pick.
    """
    if rng is not None:
        random.seed(rng)
    amount = profile["amount"]
    k = min(profile["num_stocks"], len(eligible))
    syms = list(eligible.keys())

    for _ in range(60):
        pick = random.sample(syms, k)
        if len({eligible[s]["sector"] for s in pick}) < 3:
            continue
        # random weights
        raw = [random.uniform(1, 10) for _ in pick]
        tot = sum(raw)
        holdings = [_make_holding(eligible[s], round(w / tot * 100, 1), amount)
                    for s, w in zip(pick, raw)]
        _normalise(holdings, amount)
        if is_feasible(holdings, profile):
            return holdings

    # fallback : guarantee ≥3 sectors by picking the best stock per sector
    by_sector = {}
    for s, d in eligible.items():
        by_sector.setdefault(d["sector"], []).append(d)
    chosen = []
    for sec in list(by_sector.keys())[:max(3, k)]:
        chosen.append(by_sector[sec][0])
        if len(chosen) >= k:
            break
    eq = round(100.0 / len(chosen), 1)
    holdings = [_make_holding(d, eq, amount) for d in chosen]
    return _normalise(holdings, amount)


# ═════════════════════════════════════════════════════════════════════════════
# HILL CLIMBING  (Steepest-Ascent + Random Restart)
# ═════════════════════════════════════════════════════════════════════════════
def hill_climbing(eligible, profile, fitness_fn,
                  restarts=8, max_iter=120, neighbours_per_step=20,
                  step=5.0, seed=None):
    """
    Greedy local search, exactly as taught:
      • Steepest-Ascent: at each step, generate several neighbours and move to
        the BEST one (lecture: "evaluates all neighbours and moves to the one
        offering the highest improvement").
      • Stop when no neighbour improves on the current state (a local optimum —
        lecture: "If successor has no better value than current, it returns").
      • Random Restart (lecture's named remedy): repeat from several random
        starts and keep the best, since plain hill climbing is NOT complete and
        gets stuck at local maxima / plateaus.

    Returns a result dict with the best portfolio, its fitness, the energy trace
    of the best run, and per-restart summaries.
    """
    if seed is not None:
        random.seed(seed)

    best_overall = None
    best_overall_E = float("inf")
    best_trace = []
    restart_summaries = []

    for r in range(restarts):
        current = random_initial_state(eligible, profile)
        if current is None:
            continue
        curE = energy(current, profile, fitness_fn)
        trace = [curE]

        for _ in range(max_iter):
            # --- Steepest ascent: look at several neighbours, keep the best ---
            best_neighbour, best_nE = None, curE
            for _ in range(neighbours_per_step):
                nb = random_neighbour(current, eligible, profile, step=step)
                if nb is None:
                    continue
                nE = energy(nb, profile, fitness_fn)
                if nE < best_nE:          # strictly better (lower energy)
                    best_neighbour, best_nE = nb, nE
            if best_neighbour is None:
                break                      # local optimum — no improving neighbour
            current, curE = best_neighbour, best_nE
            trace.append(curE)

        restart_summaries.append({
            "restart": r + 1,
            "fitness": round(100 - curE, 1),
            "iterations": len(trace) - 1,
        })
        if curE < best_overall_E:
            best_overall, best_overall_E = current, curE
            best_trace = trace

    return {
        "method": "Hill Climbing",
        "portfolio": _normalise(best_overall, profile["amount"]) if best_overall else [],
        "fitness": round(100 - best_overall_E, 1) if best_overall else 0,
        "energy_trace": best_trace,
        "restarts": restart_summaries,
        "n_restarts": restarts,
    }


# ═════════════════════════════════════════════════════════════════════════════
# SIMULATED ANNEALING  (lecture's exact pseudocode + geometric cooling)
# ═════════════════════════════════════════════════════════════════════════════
def simulated_annealing(eligible, profile, fitness_fn,
                        T0=10.0, alpha=0.95, Tmin=0.1,
                        iters_per_temp=12, step=5.0, seed=None):
    """
    Probabilistic local search, following the lecture pseudocode exactly:

        current ← initial_state
        T ← T0
        while T > Tmin:
            next ← random_neighbour(current)
            ΔE  ← E(next) − E(current)
            if ΔE < 0:            accept            # better → always accept
            else if rand() < e^(−ΔE/T): accept      # worse  → accept with prob.
            T ← α × T                               # geometric cooling

    The acceptance of occasional WORSE moves (with probability e^(−ΔE/T)) is what
    lets SA escape the local maxima / plateaus that trap hill climbing. As T cools
    the probability of accepting a worse move shrinks toward zero, so the search
    converges. Parameters (T0=10, α=0.95–0.99, geometric schedule) are the
    lecture's recommended values.

    Returns a result dict including the best portfolio, the energy trace, the
    temperature trace, and counts of accepted improving / worsening moves (so the
    dashboard can show that SA really did accept some bad moves).
    """
    if seed is not None:
        random.seed(seed)

    current = random_initial_state(eligible, profile)
    if current is None:
        return {"method": "Simulated Annealing", "portfolio": [], "fitness": 0,
                "energy_trace": [], "temp_trace": [], "accept_better": 0,
                "accept_worse": 0, "rejected": 0, "T0": T0, "alpha": alpha}

    curE = energy(current, profile, fitness_fn)
    best, bestE = copy.deepcopy(current), curE

    energy_trace = [curE]
    temp_trace = [T0]
    accept_better = accept_worse = rejected = 0

    T = T0
    while T > Tmin:
        for _ in range(iters_per_temp):
            nb = random_neighbour(current, eligible, profile, step=step)
            if nb is None:
                continue
            nE = energy(nb, profile, fitness_fn)
            dE = nE - curE                      # ΔE = E(next) − E(current)
            if dE < 0:
                current, curE = nb, nE          # better → accept
                accept_better += 1
            else:
                p = math.exp(-dE / T) if T > 0 else 0.0
                if random.random() < p:         # worse → accept with prob e^(−ΔE/T)
                    current, curE = nb, nE
                    accept_worse += 1
                else:
                    rejected += 1
            if curE < bestE:                    # remember best seen
                best, bestE = copy.deepcopy(current), curE
        energy_trace.append(curE)
        temp_trace.append(T)
        T = alpha * T                           # geometric cooling

    return {
        "method": "Simulated Annealing",
        "portfolio": _normalise(best, profile["amount"]),
        "fitness": round(100 - bestE, 1),
        "energy_trace": energy_trace,
        "temp_trace": temp_trace,
        "accept_better": accept_better,
        "accept_worse": accept_worse,
        "rejected": rejected,
        "T0": T0, "alpha": alpha, "Tmin": Tmin,
    }


# ═════════════════════════════════════════════════════════════════════════════
# EXPERIMENTAL COMPARISON  (Week 3 deliverable: "comparison experiments")
# ═════════════════════════════════════════════════════════════════════════════
def compare_methods(eligible, profile, fitness_fn, trials=15, seed=0):
    """
    Run the optimizers `trials` times from different random seeds and summarise.
    Randomised algorithms give different results each run (lecture: "It is
    difficult to compare randomized algorithms..."), so we report averages,
    best, worst and standard deviation across trials — a fair experimental
    comparison rather than a single lucky run.

    Three methods are compared:
      • Hill Climbing (Random Restart) — the practical greedy method
      • Simulated Annealing            — probabilistic, escapes local optima
      • Hill Climbing (Single Run)     — ONE greedy climb, no restarts; included
        to make the local-optima weakness visible (it scatters to lower peaks).
    """
    import statistics
    hc_scores, sa_scores, hc1_scores = [], [], []
    for k in range(trials):
        # Hill Climbing WITH random restart (the practical method)
        hc = hill_climbing(eligible, profile, fitness_fn, seed=seed + k)
        # Simulated Annealing
        sa = simulated_annealing(eligible, profile, fitness_fn, seed=seed + k)
        # Plain Hill Climbing — a SINGLE run, NO restarts. This deliberately
        # exposes the local-optima problem the lecture warns about: with no
        # restart crutch, a single greedy climb often halts on a lower peak.
        hc1 = hill_climbing(eligible, profile, fitness_fn, restarts=1, seed=seed + k)
        hc_scores.append(hc["fitness"])
        sa_scores.append(sa["fitness"])
        hc1_scores.append(hc1["fitness"])

    def summ(xs):
        return {
            "mean": round(statistics.mean(xs), 1),
            "best": round(max(xs), 1),
            "worst": round(min(xs), 1),
            "std": round(statistics.pstdev(xs), 2) if len(xs) > 1 else 0.0,
        }
    return {
        "trials": trials,
        "hill_climbing": summ(hc_scores),
        "simulated_annealing": summ(sa_scores),
        "hill_climbing_single": summ(hc1_scores),
        "hc_scores": hc_scores,
        "sa_scores": sa_scores,
        "hc1_scores": hc1_scores,
    }


# ═════════════════════════════════════════════════════════════════════════════
# GENETIC ALGORITHM  (Lecture 9 — Evolutionary Optimization)
# ═════════════════════════════════════════════════════════════════════════════
# Maps the lecture's GA recipe directly onto portfolio allocation:
#
#   Chromosome  : a portfolio's allocation list, e.g. [20, 30, 50]   (Slide 28)
#   Population  : a group of such portfolios                          (Slide 28)
#   Fitness     : how good a portfolio is — we reuse the SAME Week-2 fitness
#                 so GA is directly comparable to Hill Climbing and SA. (The
#                 lecture's own example fitness, Fitness = Return − Risk and the
#                 weighted form 0.5·Return+0.2·Dividend+0.3·Stability−0.4·Risk,
#                 is reproduced by hand in the Week-3/GA report.)
#   Selection   : fitter portfolios are more likely to become parents (Slide 31)
#   Crossover   : split two parents and combine their genes            (Slide 31)
#   Mutation    : small random change to one allocation                (Slide 31)
#   Termination : stop after a fixed number of generations and return the
#                 fittest chromosome ever seen                         (Slide 35)
#
# After crossover/mutation the weights may no longer sum to 100% (exactly the
# issue in the Slide-43 exercise, where a child summed to 130), so every new
# chromosome is renormalised back to 100% and checked for feasibility.

def _chromosome_fitness(holdings, profile, fitness_fn):
    """Fitness of one chromosome (portfolio). Higher = better."""
    return fitness_fn(holdings, profile)


def _crossover(parent_a, parent_b, profile, eligible=None):
    """
    Single-point crossover (Lecture 9, Slide 31). Split both parents at a random
    gene and combine. After stock-swap mutation the two parents may hold different
    stocks, so the child can contain duplicate symbols; we merge duplicates (adding
    their weights) and, if that leaves fewer than three holdings, top up from the
    other parent. The child's weights are renormalised to 100%.
    """
    amount = profile["amount"]
    n = min(len(parent_a), len(parent_b))
    if n < 2:
        return _normalise(copy.deepcopy(parent_a), amount)
    point = random.randint(1, n - 1)
    head = copy.deepcopy(parent_a[:point])
    tail = copy.deepcopy(parent_b[point:])
    # merge by symbol so the child has no duplicate stocks
    merged = {}
    for h in head + tail:
        if h["symbol"] in merged:
            merged[h["symbol"]]["alloc_pct"] += h["alloc_pct"]
        else:
            merged[h["symbol"]] = h
    child = list(merged.values())
    # if collapsing duplicates left too few holdings, add distinct ones from parent A
    if len(child) < min(3, len(parent_a)):
        for h in parent_a:
            if h["symbol"] not in merged:
                child.append(copy.deepcopy(h)); merged[h["symbol"]] = h
            if len(child) >= len(parent_a):
                break
    return _normalise(child, amount)


def _mutate(holdings, profile, rate=0.3, step=8.0, eligible=None, swap_rate=0.35):
    """
    Mutation (Lecture 9, Slide 31). Two kinds of small random change:
      (a) WEIGHT mutation — nudge one holding's weight by a small random amount;
      (b) STOCK-SWAP mutation — replace one held stock with an eligible un-held
          stock (keeping its weight). This lets the chromosome change WHICH assets
          it holds, not only their proportions, so the population can explore the
          full space (the lecture's chromosome encodes the portfolio itself).
    Always renormalised back to 100% and only applied when feasible.
    """
    amount = profile["amount"]
    if random.random() >= rate or len(holdings) < 2:
        return holdings
    child = copy.deepcopy(holdings)
    # (b) stock-swap mutation
    if eligible is not None and random.random() < swap_rate:
        held = {h["symbol"] for h in child}
        pool = [d for s, d in eligible.items() if s not in held]
        if pool:
            i = random.randrange(len(child))
            newd = random.choice(pool)
            child[i] = _make_holding(newd, child[i]["alloc_pct"], amount)
            cand = _normalise(child, amount)
            return cand if is_feasible(cand, profile) else holdings
    # (a) weight mutation
    i = random.randrange(len(child))
    delta = random.uniform(-step, step)
    child[i]["alloc_pct"] = max(1.0, child[i]["alloc_pct"] + delta)
    cand = _normalise(child, amount)
    return cand if is_feasible(cand, profile) else holdings


def _tournament_select(population, scored, k=3):
    """
    Tournament selection: pick k random chromosomes, return the fittest. This
    realises 'strong portfolios survive, weak portfolios die' (Slide 31) while
    still giving weaker ones a chance, preserving diversity.
    """
    contenders = random.sample(range(len(population)), min(k, len(population)))
    best = max(contenders, key=lambda i: scored[i])
    return population[best]


def genetic_algorithm(eligible, profile, fitness_fn,
                      pop_size=40, generations=80, elite=3,
                      mutation_rate=0.25, tournament_k=3, seed=None):
    """
    Genetic Algorithm for portfolio optimisation, following Lecture 9.

    Steps (mirrors Slide 32 & 37):
      1. Encode & initialise   — build a population of random feasible portfolios
      2. Evaluate fitness      — score every chromosome
      3. Selection             — tournament selection of parents
      4. Crossover             — single-point, then renormalise to 100%
      5. Mutation              — small random change, then renormalise
      6. Elitism               — carry the best `elite` chromosomes unchanged
      7. Termination           — stop after `generations`; return the fittest

    Returns a result dict with the best portfolio, its fitness, the best/average
    fitness per generation (for the convergence plot), and the parameters used.
    """
    if seed is not None:
        random.seed(seed)

    # --- 1. initial population (all share the same stock set for clean crossover) ---
    base = random_initial_state(eligible, profile)
    if base is None:
        return {"method": "Genetic Algorithm", "portfolio": [], "fitness": 0,
                "best_per_gen": [], "avg_per_gen": [], "pop_size": pop_size,
                "generations": generations}
    syms = [h["symbol"] for h in base]
    amount = profile["amount"]

    def random_chromosome():
        # Most chromosomes start from the shared base stock set with random weights;
        # some start from an entirely different random feasible portfolio, so the
        # initial population already spans different stock combinations.
        if random.random() < 0.5:
            alt = random_initial_state(eligible, profile)
            if alt is not None:
                return alt
        raw = [random.uniform(1, 10) for _ in syms]
        tot = sum(raw)
        hs = [_make_holding(eligible[s], round(w / tot * 100, 1), amount)
              for s, w in zip(syms, raw)]
        return _normalise(hs, amount)

    population = [random_chromosome() for _ in range(pop_size)]

    best_per_gen, avg_per_gen = [], []
    best_overall, best_fit = None, -1e9

    for _gen in range(generations):
        # --- 2. evaluate ---
        scored = [_chromosome_fitness(c, profile, fitness_fn) for c in population]
        # track best & average for the convergence curve
        gbest_i = max(range(len(scored)), key=lambda i: scored[i])
        best_per_gen.append(round(scored[gbest_i], 2))
        avg_per_gen.append(round(sum(scored) / len(scored), 2))
        if scored[gbest_i] > best_fit:
            best_fit = scored[gbest_i]
            best_overall = copy.deepcopy(population[gbest_i])

        # --- 6. elitism: keep the top `elite` chromosomes ---
        order = sorted(range(len(population)), key=lambda i: scored[i], reverse=True)
        new_pop = [copy.deepcopy(population[i]) for i in order[:elite]]

        # --- 3-5. fill the rest by selection -> crossover -> mutation ---
        while len(new_pop) < pop_size:
            pa = _tournament_select(population, scored, k=tournament_k)
            pb = _tournament_select(population, scored, k=tournament_k)
            child = _crossover(pa, pb, profile, eligible=eligible)
            child = _mutate(child, profile, rate=mutation_rate, eligible=eligible)
            if is_feasible(child, profile):
                new_pop.append(child)
            else:
                new_pop.append(_normalise(copy.deepcopy(pa), amount))  # fall back to a parent
        population = new_pop

    return {
        "method": "Genetic Algorithm",
        "portfolio": _normalise(best_overall, amount) if best_overall else [],
        "fitness": round(best_fit, 1),
        "best_per_gen": best_per_gen,
        "avg_per_gen": avg_per_gen,
        "pop_size": pop_size,
        "generations": generations,
        "elite": elite,
        "mutation_rate": mutation_rate,
    }


# ═════════════════════════════════════════════════════════════════════════════
# LECTURE WORKED EXAMPLE  —  Genetic Algorithm on  f(x) = x^2   (Lecture 9, Sl. 37-40)
# ═════════════════════════════════════════════════════════════════════════════
# This reproduces the textbook GA hand-calculation EXACTLY, so the report can show
# every probability, expected-count, crossover and mutation step and arrive at the
# same outputs the slide gives. It is a teaching/demonstration routine (binary GA on
# maximise f(x)=x^2, x in 0..31), separate from the portfolio GA above.
#
# Slide conventions reproduced:
#   * Prob / %Prob column is normalised by the MAXIMUM fitness in the population.
#   * Expected Count = f(x) / average_fitness.
#   * Selection (Actual Count) follows the slide's mating pool.

def ga_fx_squared_demo():
    """
    Returns the full worked f(x)=x^2 GA table for one generation (matches the
    lecture slide). Output is a dict with the initial-population table and the
    crossover+mutation table, ready to render in the report.
    """
    def val(b):  return int(b, 2)
    def fx(b):   return val(b) ** 2

    # ---- Generation 1 : initial population (Slide 38) ----
    pop = ["01100", "11001", "00101", "10011"]
    f   = [fx(b) for b in pop]
    S, mx, n = sum(f), max(f), len(pop)
    avg = S / n
    init_rows = []
    actual_count = [1, 2, 0, 1]   # slide's selected mating counts
    for i, b in enumerate(pop):
        init_rows.append({
            "string": b,
            "x": val(b),
            "fx": f[i],
            "prob": round(f[i] / mx, 2),          # normalised by MAX (slide)
            "pct_prob": round(f[i] / mx * 100, 2),
            "expected": round(f[i] / avg, 2),     # f / average
            "actual": actual_count[i],
        })
    init_summary = {"sum": S, "avg": round(avg, 2), "max": mx}

    # ---- Crossover + Mutation (Slide 39) ----
    # Mating pool & crossover points exactly as the slide:
    #   (01100, 11001) at point 4 ; (11001, 10011) at point 2
    def crossover(a, b, p):
        return a[:p] + b[p:], b[:p] + a[p:]
    o1, o2 = crossover("01100", "11001", 4)
    o3, o4 = crossover("11001", "10011", 2)
    offspring = [o1, o2, o3, o4]
    # mutation -> slide's generation-2 population
    mutated = ["11101", "11000", "11011", "10100"]
    cx_rows = []
    pool   = ["01100", "11001", "11001", "10011"]
    points = [4, "", 2, ""]
    for i in range(4):
        cx_rows.append({
            "pool": pool[i],
            "point": points[i],
            "offspring": offspring[i],
            "ox": val(offspring[i]),
            "ofit": fx(offspring[i]),
            "mutated": mutated[i],
            "mx": val(mutated[i]),
            "mfit": fx(mutated[i]),
        })
    cx_summary = {
        "offspring_sum": sum(fx(o) for o in offspring),   # = 1763 (slide)
        "gen2_sum": sum(fx(mm) for mm in mutated),        # = 2546 (slide)
        "gen2_max": max(fx(mm) for mm in mutated),        # = 841  (slide)
    }
    return {"init_rows": init_rows, "init_summary": init_summary,
            "cx_rows": cx_rows, "cx_summary": cx_summary}
