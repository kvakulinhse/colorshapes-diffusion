"""Recompute the main ColorShapes tables from the saved evaluation (standard library)."""
import csv
import io
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import mean


def vector(s):
    return tuple(map(int, s.split(",")))


def f1(target, prediction):
    hits = sum(map(min, target["c"], prediction["p"]))
    return 2 * hits / (target["N"] + prediction["P"])


def load():
    with zipfile.ZipFile(Path(__file__).with_name("evaluation.zip")) as archive:
        path, = [name for name in archive.namelist() if name.endswith("/samples.csv")]
        with archive.open(path) as src:
            rows = list(csv.DictReader(io.TextIOWrapper(src, encoding="utf-8-sig")))
    assert len(rows) == len({(r["strategy"], r["target"], r["repeat"]) for r in rows}) == 3952
    for r in rows:
        c, p = vector(r["target"]), vector(r["pred"])
        r.update(c=c, p=p, N=sum(c), P=sum(p)+int(r["unknown"]), H=float(r["H"]))
        r["score"] = f1(r, r)
        r["hit"] = int(c == p and int(r["unknown"]) == 0)
        assert abs(r["score"] - float(r["f1"])) < 1e-6
        assert r["hit"] == int(r["exact"])
        assert abs(r["N"] - r["P"]) == int(float(r["count_mae"]))
    return rows


def main():
    groups = defaultdict(list)
    for r in load():
        groups[r["split"], r["strategy"]].append(r)
    print("split method n F1 MAE exact correct_total")
    for key, rows in sorted(groups.items()):
        print(*key, len(rows), round(mean(r["score"] for r in rows), 4),
              round(mean(abs(r["N"]-r["P"]) for r in rows), 4),
              sum(r["hit"] for r in rows), sum(r["N"] == r["P"] for r in rows))
    print("ID method N n F1 mean_detected")
    for (split, method), rows in sorted(groups.items()):
        if split == "ID":
            for n in range(1, 9):
                g = [r for r in rows if r["N"] == n]
                print(method, n, len(g), round(mean(r["score"] for r in g), 4),
                      round(mean(r["P"] for r in g), 4))
    pool = [r for r in groups["ID", "cond"] if r["N"] == 8]
    print("ID conditional N=8: H n observed random gap")
    for lo, hi in [(-1, 0), (0, 1), (1, 1.5), (1.5, 2)]:
        g = [r for r in pool if lo < r["H"] <= hi]
        observed = mean(r["score"] for r in g)
        baseline = mean(f1(r, other) for r in g for other in pool)
        print("0" if hi == 0 else f"({lo},{hi}]", len(g),
              *(round(v, 4) for v in [observed, baseline, observed-baseline]))


if __name__ == "__main__":
    main()
