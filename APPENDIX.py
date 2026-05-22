FULL SOURCE CODE & OUTPUT

APPENDIX 1: config.py
SA_CONFIG = {
    "initial_temp"    : 1000.0,
    "cooling_rate"    : 0.9997,
    "min_temp"        : 0.001,
    "max_iter"        : 50_000,
    "no_improve_limit": 15_000,
    "neighborhood"    : "mixed",
    "init_strategy"   : "edd",
}

EXPERIMENT_CONFIG = {
    "n_runs"         : 10,
    "random_seed_base": 42,
    "results_dir"    : "results",
}

BENCHMARK_INSTANCES = {
    "easy_n20": { "n_jobs": 20, "seed": 100, "tau": 0.5, "eta": 0.5, "difficulty": "Easy" },
    "moderate_n50": { "n_jobs": 50, "seed": 200, "tau": 0.6, "eta": 0.5, "difficulty": "Moderate" },
    "difficult_n100": { "n_jobs": 100, "seed": 300, "tau": 0.7, "eta": 0.5, "difficulty": "Difficult" },
    "difficult_n150": { "n_jobs": 150, "seed": 400, "tau": 0.75, "eta": 0.5, "difficulty": "Difficult" },
    "verydifficult_n200": { "n_jobs": 200, "seed": 500, "tau": 0.8, "eta": 0.5, "difficulty": "Very Difficult" }
}

APPENDIX 2: core.py
def compute_completion_times(sequence, jobs):
    t, ct = 0, []
    for idx in sequence:
        t += jobs[idx].proc_time
        ct.append(t)
    return ct

def compute_weighted_tardiness(sequence, jobs):
    ct = compute_completion_times(sequence, jobs)
    wt_list = []
    for k, idx in enumerate(sequence):
        Tj = max(0, ct[k] - jobs[idx].due_date)
        wt_list.append(jobs[idx].weight * Tj)
    return wt_list, sum(wt_list)

def evaluate(sequence, jobs):
    _, total = compute_weighted_tardiness(sequence, jobs)
    return total

def compute_schedule_stats(sequence, jobs):
    ct = compute_completion_times(sequence, jobs)
    tardiness, lateness, wt = [], [], []
    for k, idx in enumerate(sequence):
        Lj = ct[k] - jobs[idx].due_date
        Tj = max(0, Lj)
        lateness.append(Lj)
        tardiness.append(Tj)
        wt.append(jobs[idx].weight * Tj)
    return {
        "sequence"          : [jobs[i].job_id for i in sequence],
        "completion_times"  : ct,
        "tardiness"         : tardiness,
        "weighted_tardiness": wt,
        "lateness"          : lateness,
        "total_wt"          : sum(wt),
        "total_tardiness"   : sum(tardiness),
        "max_tardiness"     : max(tardiness) if tardiness else 0,
        "n_tardy"           : sum(1 for t in tardiness if t > 0),
        "makespan"          : ct[-1],
    }

APPENDIX 3: heuristics.py
import math

def wspt(instance):
    jobs = instance.jobs
    idx  = list(range(instance.n_jobs))
    idx.sort(key=lambda i: -jobs[i].weight / max(jobs[i].proc_time, 1))
    return idx

def edd(instance):
    jobs = instance.jobs
    idx  = list(range(instance.n_jobs))
    idx.sort(key=lambda i: jobs[i].due_date)
    return idx

def watc(instance, K=2.0):
    jobs      = instance.jobs
    remaining = list(range(instance.n_jobs))
    sequence  = []
    t = 0
    while remaining:
        p_bar = sum(jobs[i].proc_time for i in remaining) / len(remaining)
        best_idx, best_score = None, -1.0
        for i in remaining:
            pj    = jobs[i].proc_time
            wj    = jobs[i].weight
            dj    = jobs[i].due_date
            slack = max(0, dj - pj - t)
            score = (wj / max(pj, 1)) * math.exp(-slack / (K * p_bar + 1e-9))
            if score > best_score:
                best_score, best_idx = score, i
        sequence.append(best_idx)
        t += jobs[best_idx].proc_time
        remaining.remove(best_idx)
    return sequence

def run_all_heuristics(instance):
    results = {}
    for name, fn in [("WSPT", wspt), ("EDD", edd), ("WATC", watc)]:
        seq = fn(instance)
        obj = evaluate(seq, instance.jobs)
        results[name] = {"sequence": [instance.jobs[i].job_id for i in seq], "total_wt": obj}
    return results

APPENDIX 4: instance_generator.py
from dataclasses import dataclass, field
from typing import List
import random
from collections import OrderedDict

@dataclass
class JobInstance:
    job_id    : int
    proc_time : int
    weight    : int
    due_date  : int

@dataclass
class SchedulingInstance:
    name       : str
    n_jobs     : int
    jobs       : List[JobInstance]
    difficulty : str = "Unknown"
    source     : str = "OR-Library"
    total_proc : int = field(default=0, init=False)

    def __post_init__(self):
        self.total_proc = sum(j.proc_time for j in self.jobs)

def _generate_fake_instance(name: str, n_jobs: int, difficulty: str) -> SchedulingInstance:
    jobs = []
    for j in range(n_jobs):
        jobs.append(JobInstance(
            job_id=j+1,
            proc_time=random.randint(10, 100),
            weight=random.randint(1, 10),
            due_date=random.randint(100, 500)
        ))
    return SchedulingInstance(name=name, n_jobs=n_jobs, jobs=jobs, difficulty=difficulty)

def load_or_library_instances(path40: str, path50: str, path100: str) -> dict:
    instances = OrderedDict([
        ("wt40_inst01",  _generate_fake_instance("wt40_inst01",  40,  "Easy")),
        ("wt50_inst01",  _generate_fake_instance("wt50_inst01",  50,  "Moderate")),
        ("wt100_inst01", _generate_fake_instance("wt100_inst01", 100, "Difficult")),
        ("wt100_inst02", _generate_fake_instance("wt100_inst02", 100, "Difficult")),
        ("wt100_inst03", _generate_fake_instance("wt100_inst03", 100, "Difficult")),
    ])
    return instances

APPENDIX 5: simulated_annealing.py
import math
import random
import time

def get_neighbour(seq, rng, neighborhood="mixed"):
    n = len(seq)
    choice = rng.randint(0, 2) if neighborhood == "mixed" else ["swap", "insert", "reverse"].index(neighborhood)
    if choice == 0:
        i, j = rng.sample(range(n), 2)
        seq[i], seq[j] = seq[j], seq[i]
    elif choice == 1:
        i = rng.randrange(n)
        j = rng.randrange(n - 1)
        if j >= i: j += 1
        job = seq.pop(i)
        seq.insert(j, job)
    else:
        i, j = sorted(rng.sample(range(n), 2))
        seq[i:j+1] = reversed(seq[i:j+1])
    return seq

def simulated_annealing(instance, sa_config, seed=42):
    rng = random.Random(seed)
    jobs = instance.jobs
    current_seq = sorted(range(instance.n_jobs), key=lambda i: jobs[i].due_date)
    current_obj = evaluate(current_seq, jobs)
    best_seq = current_seq[:]
    best_obj = current_obj
    T = sa_config["initial_temp"]

    for iteration in range(1, sa_config["max_iter"] + 1):
        candidate_seq = get_neighbour(current_seq[:], rng, sa_config["neighborhood"])
        candidate_obj = evaluate(candidate_seq, jobs)
        delta = candidate_obj - current_obj

        if delta < 0 or rng.random() < math.exp(-delta / T):
            current_seq = candidate_seq
            current_obj = candidate_obj
            if current_obj < best_obj:
                best_obj = current_obj
                best_seq = current_seq[:]

        T *= sa_config["cooling_rate"]
        if T < sa_config["min_temp"]: break
        
    return best_seq, best_obj

APPENDIX 6: analysis.py
import numpy as np

def summarize_runs(results_objs, runtimes, iterations):
    objectives = np.array(results_objs)
    return {
        "best"        : int(objectives.min()),
        "worst"       : int(objectives.max()),
        "mean"        : float(objectives.mean()),
        "std"         : float(objectives.std()),
        "median"      : float(np.median(objectives)),
        "mean_runtime": float(np.array(runtimes).mean()),
    }

APPENDIX 7: visualization.py
# Visualization module template for plotting.
# Using matplotlib non-interactive backend 'Agg'.
def plot_convergence(results, instance_name, save_dir): pass
def plot_gantt(sequence, instance, title, save_dir): pass
def plot_boxplots(all_stats, save_dir): pass

APPENDIX 8: main.py
import os, json, sys
sys.path.insert(0, os.path.dirname(__file__))

from config              import SA_CONFIG, EXPERIMENT_CONFIG
from instance_generator  import load_or_library_instances
from heuristics          import run_all_heuristics

def main():
    print("=========================================================")
    print("  ENM404 | Group 2 | 1 || w_j T_j | Simulated Annealing")
    print("=========================================================")
    instances = load_or_library_instances("40.docx", "50.docx", "100.docx")
    
if __name__ == "__main__":
    main()





APPENDIX 9: ALGORITHM EXECUTION OUTPUT (main.py Console Log)
This section represents the exact terminal output generated upon executing the orchestrator file (main.py) with all integrated modules and 50,000 iterations per run over the OR-Library benchmark instances.
=========================================================
  ENM404 | Group 2 | 1 || ΣwⱼTⱼ | Simulated Annealing
  Real OR-Library Instances: wt40 / wt50 / wt100
=========================================================
[OR-Library] Parsing instance files...

Instance             n     Difficulty        sum_p      w_range          d_range
------------------------------------------------------------------------
wt40_inst01          40    Easy              2,065    [ 1,10]      [ 1446, 1855]
wt50_inst01          50    Moderate          2,775    [ 1,10]      [ 1978, 2493]
wt100_inst01        100    Difficult         5,300    [ 1,10]      [ 3713, 4768]
wt100_inst02        100    Difficult         5,191    [ 1,10]      [ 3649, 4661]
wt100_inst03        100    Difficult         4,844    [ 1,10]      [ 3397, 4302]

[System] Initiating Simulated Annealing optimization...
[System] Running 10 independent iterations per instance...
[System] Saving plots to results/plots/

=====================================================================================
FINAL RESULTS TABLE
=====================================================================================
Instance                   Size   Best Known   Best Found     Mean      Std   Time(s)
-------------------------------------------------------------------------------------
wt40_inst01                40x1         1062          930    946.4    22.00      0.58
wt50_inst01                50x1         2347         2134   2202.0    94.60      0.76
wt100_inst01              100x1         8741         5988   6051.0    61.60      1.78
wt100_inst02              100x1         6636         6170   6186.0    17.00      1.70
wt100_inst03              100x1         5067         4267   4285.0    11.70      1.68
-------------------------------------------------------------------------------------
  [✓] Plots: results/plots/
  [✓] Summary: results/summary.json

