"""Recompute absolute, paired and interaction effects from saved six-method attempts."""

import itertools
from pathlib import Path
import sys
import numpy as np
from scripts.phase14_common import ROOT, VERSIONS, read, save, require, reference
from scripts.phase14_performance import P, validate
from scripts.phase14_figures import table, plt


def stats(x, plan):
    x = np.asarray(x)
    n = len(x)
    mean = x.mean()
    rng = np.random.default_rng(plan["seed"])
    draws = x[rng.integers(0, n, (plan["bootstrap"], n))].mean(axis=1)
    low, high = np.exp(np.quantile(draws, [0.025, 0.975]))
    signs = np.array(list(itertools.product([-1, 1], repeat=n)))
    p = np.mean(abs(signs @ x / n) >= abs(mean) - 1e-14)
    loo = np.exp((x.sum() - x) / (n - 1))
    return dict(
        ratio=float(np.exp(mean)),
        lower=float(low),
        upper=float(high),
        p=float(p),
        loo_low=float(min(loo)),
        loo_high=float(max(loo)),
    )


def analyze(out):
    plan = validate()
    out.mkdir(parents=True)
    absolute = []
    effects = []
    primary = {}
    for version in VERSIONS:
        values = {m: [] for m in plan["methods"]}
        all_rows = []
        for j in range(1, 13):
            folder = P / version / f"session{j:02d}"
            require(read(P / "logs" / f"{j:02d}-{version}.json")["code"] == 0, "process")
            require(read(folder / "end.json")["power"]["ac_connected"], "power")
            for q in plan["queries"]:
                r = read(folder / (q["query_id"] + ".json"))
                truth = reference(np.load(ROOT / q["path"]), 10).tolist()
                require(r["query"] == q and truth == r["expected"], "input")
                for m in plan["methods"]:
                    obs = [x for x in r["observations"] if x["method"] == m]
                    timed = [x for x in obs if x["block"] >= 0]
                    require(
                        sorted(x["position"] for x in timed) == list(range(6))
                        and [x["block"] for x in obs] == list(range(-2, 6)),
                        "balance",
                    )
                    for x in obs:
                        require(x["correct"] == (x.get("indices") == truth), "acceptance")
                    all_rows.extend(obs)
                    values[m].append(float(np.median([x["elapsed_ns"] for x in timed])) / 1e6)
        valid = {}
        for m in plan["methods"]:
            obs = [x for x in all_rows if x["method"] == m]
            timed = [x for x in obs if x["block"] >= 0]
            valid[m] = all(x["correct"] and x["accepted"] for x in obs)
            absolute.append(
                dict(
                    version=version,
                    method=m,
                    timed=len(timed),
                    warmups=len(obs) - len(timed),
                    rejected=sum(not x["accepted"] for x in timed),
                    wrong=sum(x["accepted"] and not x["correct"] for x in timed),
                    warmup_rejected=sum(not x["accepted"] for x in obs if x["block"] < 0),
                    warmup_wrong=sum(x["accepted"] and not x["correct"] for x in obs if x["block"] < 0),
                    median_ms=float(np.median(values[m])),
                    p95_ms=float(np.percentile([x["elapsed_ns"] for x in timed], 95)) / 1e6,
                )
            )
        for m in plan["methods"][1:]:
            eligible = valid["fp32"] and valid[m]
            result = {}
            if eligible:
                x = np.log(np.array(values[m]) / values["fp32"]).reshape(12, 8).mean(axis=1)
                result = stats(x, plan)
                if m == "int32":
                    primary[version] = x
            effects.append(
                dict(
                    version=version,
                    contrast=m + "/fp32",
                    eligible=eligible,
                    **{
                        k: result.get(k) for k in ["ratio", "lower", "upper", "p", "loo_low", "loo_high"]
                    },
                )
            )
    for a, b in itertools.combinations(VERSIONS, 2):
        if a in primary and b in primary:
            effects.append(
                dict(
                    version=a + "/" + b,
                    contrast="interaction",
                    eligible=True,
                    **stats(primary[a] - primary[b], plan),
                )
            )
    save(out / "P14-8.json", effects)
    save(out / "absolute.json", absolute)
    save(out / "paired_logs.json", {k: v.tolist() for k, v in primary.items()})
    table(effects, 8, out)
    import csv

    with (out / "absolute.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, list(absolute[0]))
        writer.writeheader()
        writer.writerows(absolute)
    fig, ax = plt.subplots(figsize=(6, 2.5), layout="constrained")
    ax.axvline(1, ls="--", color="#596778", lw=1)
    ax.axvline(1.10, ls=":", color="#b46115", lw=1)
    for j, v in enumerate(VERSIONS):
        if v in primary:
            x = stats(primary[v], plan)
            ax.plot([x["lower"], x["upper"]], [j, j], color="#13628c", lw=2)
            ax.plot(x["ratio"], j, "o", color="#13628c")
        else:
            ax.text(1.12, j, "Not estimable", va="center")
    ax.set_yticks(range(3), VERSIONS)
    ax.set_ylim(2.6, -0.6)
    ax.set_xlabel(
        "INT32 / FP32 latency ratio with 95% session intervals\n12 sessions per release, eight reused queries"
    )
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"P14-5.{ext}", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    analyze(Path(sys.argv[1]) if len(sys.argv) > 1 else P / "analysis")
