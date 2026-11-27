import csv, glob, sys
import numpy as np


def load(pattern):
    out = {}
    for f in sorted(glob.glob(pattern)):
        row = list(csv.DictReader(open(f)))[-1]
        for k, v in row.items():
            if k.startswith("success_env"):
                i = int(k[len("success_env"):])
                if i in out and abs(out[i] - float(v)) > 1e-12:
                    raise SystemExit(f"task {i} appears twice with different "
                                     f"values ({out[i]} vs {v}) in {f}")
                out[i] = float(v)
    return out


def main():
    pattern, n_expected = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 90
    d = load(pattern)
    missing = sorted(set(range(n_expected)) - set(d))
    if missing:
        raise SystemExit(f"missing {len(missing)} tasks: {missing[:10]}")
    v = np.array([d[i] for i in range(n_expected)])
    print(f"tasks {len(v)}   mean {100*v.mean():.2f}%   "
          f"perfect {(v==1).sum()}/{len(v)}   zero {(v==0).sum()}/{len(v)}")
    print(" ".join(f"{100*x:.0f}" for x in v))


if __name__ == "__main__":
    main()
