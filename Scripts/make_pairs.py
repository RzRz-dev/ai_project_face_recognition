
import argparse
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aligned", required=True, help="Carpeta con subcarpetas por identidad")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", type=int, default=6000, help="Total de pares (mitad +, mitad -)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    ids = {}
    for d in sorted(Path(args.aligned).iterdir()):
        if d.is_dir() and not d.name.startswith("_"):
            files = sorted(d.glob("*.jpg"))
            if files:
                ids[d.name] = files
    multi = [i for i, f in ids.items() if len(f) >= 2]
    names = list(ids)
    if not multi or len(names) < 2:
        raise SystemExit("Se necesitan al menos 2 identidades y alguna con 2+ imagenes")

    half = args.pairs // 2
    pos, neg = set(), set()
    tries = 0
    while (len(pos) < half or len(neg) < half) and tries < args.pairs * 50:
        tries += 1
        if len(pos) < half:
            a, b = rng.sample(ids[rng.choice(multi)], 2)
            pos.add(tuple(sorted((str(a), str(b)))))
        if len(neg) < half:
            i, j = rng.sample(names, 2)
            neg.add((str(rng.choice(ids[i])), str(rng.choice(ids[j]))))

    lines = [f"{a} {b} 1" for a, b in pos] + [f"{a} {b} 0" for a, b in neg]
    rng.shuffle(lines)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(pos)} pares positivos + {len(neg)} negativos -> {args.out}")


if __name__ == "__main__":
    main()
