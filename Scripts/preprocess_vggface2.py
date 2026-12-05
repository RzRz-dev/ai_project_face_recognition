
import argparse
import csv
import os
import random
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool, cpu_count
from pathlib import Path

import cv2
import numpy as np

from face_align import SIZE, align_face, crop_bbox, landmarks_valid

cv2.setNumThreads(1)  # un hilo de OpenCV por proceso; el paralelismo lo da Pool
IMG_EXT = {".jpg", ".jpeg", ".png"}

_MADE_DIRS = set()  # cache por proceso: makedirs() 3.3M veces es caro


def ensure_dir(path):
    if path not in _MADE_DIRS:
        os.makedirs(path, exist_ok=True)
        _MADE_DIRS.add(path)


# ----------------------------------------------------------------------------- utilidades
def strip_ext(name):
    base, ext = os.path.splitext(name)
    return base if ext.lower() in IMG_EXT else name


def load_csv(path):
    """CSV 'NOMBRE, v1, v2, ...' -> {nombre_sin_extension: array}. Salta la cabecera."""
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row:
                continue
            try:
                vals = [float(v) for v in row[1:]]
            except ValueError:
                continue  # cabecera
            out[strip_ext(row[0].strip().strip('"'))] = np.array(vals, dtype=np.float32)
    return out


def read_list(path):
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


# ----------------------------------------------------------------------------- trabajador
def work(task):
    src, dst, lm, bb = task
    if os.path.exists(dst):
        return "exists", src
    img = cv2.imread(src)
    if img is None:
        return "no_image", src

    face, status = None, None
    if lm is not None and lm.size == 10 and landmarks_valid(lm.reshape(5, 2)):
        face, status = align_face(img, lm.reshape(5, 2)), "aligned"
    if face is None and bb is not None and bb.size == 4:
        face, status = crop_bbox(img, *bb), "bbox_fallback"
    if face is None:
        return "skipped", src

    ensure_dir(os.path.dirname(dst))
    tmp = dst + ".tmp.jpg"  # escritura atomica: un corte no deja archivos a medias
    cv2.imwrite(tmp, face, [cv2.IMWRITE_JPEG_QUALITY, 95])
    os.replace(tmp, dst)
    return status, src


# ----------------------------------------------------------------------------- verificacion
def draw_check(rels, lms, root, out_dir, n, rng):
    """Dibuja los 5 landmarks numerados (1..5) sobre n imagenes para validar el orden."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cands = [r for r in rels if strip_ext(r) in lms and lms[strip_ext(r)].size == 10]
    rng.shuffle(cands)
    k = 0
    for rel in cands:
        if k >= n:
            break
        img = cv2.imread(str(root / rel))
        if img is None:
            continue  # la imagen no esta en disco: probar otra
        pts = lms[strip_ext(rel)].reshape(5, 2)
        r = max(2, min(img.shape[:2]) // 80)
        for i, (x, y) in enumerate(pts):
            cv2.circle(img, (int(x), int(y)), r, (0, 255, 0), -1)
            cv2.putText(img, str(i + 1), (int(x) + r, int(y) - r),
                        cv2.FONT_HERSHEY_SIMPLEX, max(0.4, r / 4), (0, 0, 255), max(1, r // 2))
        cv2.imwrite(str(out_dir / f"landmarks_{k:02d}.jpg"), img)
        k += 1
    if k == 0:
        print("AVISO: ninguna imagen con landmarks se encontro en --root. Revisa --root y los nombres del CSV.")
    print(f"{k} imagenes de verificacion en {out_dir}.\n"
          "Esperado: 1=ojo izq, 2=ojo der, 3=nariz, 4=boca izq, 5=boca der "
          "(izq/der desde la imagen).")


def make_grid(paths, out_file, cols=8, guides=False):
    imgs = [cv2.imread(str(p)) for p in paths]
    imgs = [i for i in imgs if i is not None]
    if not imgs:
        return
    rows = (len(imgs) + cols - 1) // cols
    canvas = np.zeros((rows * SIZE, cols * SIZE, 3), np.uint8)
    for k, im in enumerate(imgs):
        r, c = divmod(k, cols)
        canvas[r * SIZE:(r + 1) * SIZE, c * SIZE:(c + 1) * SIZE] = im
    if guides:  # linea a la altura esperada de los ojos (y ~ 52) en cada fila
        for r in range(rows):
            cv2.line(canvas, (0, r * SIZE + 52), (cols * SIZE, r * SIZE + 52), (0, 255, 255), 1)
    cv2.imwrite(str(out_file), canvas)


# ----------------------------------------------------------------------------- principal
def main():
    ap = argparse.ArgumentParser(description="Preprocesamiento VGGFace2 -> 112x112 alineadas")
    ap.add_argument("--root", required=True, help="Carpeta de imagenes (con subcarpetas nXXXXXX)")
    ap.add_argument("--landmarks", required=True, help="loose_landmark_*.csv")
    ap.add_argument("--bbox", help="loose_bb_*.csv (respaldo si no hay landmarks validos)")
    ap.add_argument("--list", help="train_list.txt / test_list.txt (si no, se usa el CSV de landmarks)")
    ap.add_argument("--out", required=True, help="Carpeta de salida (ej. data/aligned)")
    ap.add_argument("--split-name", default="train", help="Subcarpeta de salida: train o test")
    ap.add_argument("--min-imgs", type=int, default=20, help="Descartar identidades con menos imagenes")
    ap.add_argument("--subset-ids", type=int, default=0, help="Usar solo N identidades (0 = todas)")
    ap.add_argument("--max-per-id", type=int, default=0, help="Max imagenes por identidad (0 = todas)")
    ap.add_argument("--val-ids", type=int, default=0, help="Identidades apartadas para validacion (solo train)")
    ap.add_argument("--workers", type=int, default=max(1, cpu_count() - 1))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--draw-check", type=int, default=0, help="Dibujar landmarks en N imagenes y salir")
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    rng = random.Random(args.seed)

    print("Leyendo CSVs...")
    lms = load_csv(args.landmarks)
    bbs = load_csv(args.bbox) if args.bbox else {}
    if args.list:
        rels = read_list(args.list)
    else:  # sin lista: usar lo que REALMENTE hay en disco (el CSV puede cubrir muchas mas imagenes)
        rels = []
        for d in sorted(os.scandir(root), key=lambda e: e.name):
            if d.is_dir():
                rels += [f"{d.name}/{f.name}" for f in os.scandir(d.path)
                         if f.name.lower().endswith(tuple(IMG_EXT))]
    matched = sum(1 for r in rels if strip_ext(r) in lms)
    print(f"{len(rels)} imagenes a considerar, {matched} con landmarks en el CSV "
          f"(el CSV tiene {len(lms)}), {len(bbs)} bbox")

    if args.draw_check:
        draw_check(rels, lms, root, out / "_check", args.draw_check, rng)
        return

    # --- agrupar por identidad, filtrar, submuestrear
    by_id = defaultdict(list)
    for r in rels:
        by_id[r.split("/")[0]].append(r)
    ids = sorted(i for i, v in by_id.items() if len(v) >= args.min_imgs)
    print(f"{len(ids)} identidades con >= {args.min_imgs} imagenes (de {len(by_id)})")
    if args.subset_ids and args.subset_ids < len(ids):
        ids = sorted(rng.sample(ids, args.subset_ids))

    # --- identidades de validacion: se guardan en disco para que no cambien entre ejecuciones
    val_ids = set()
    if args.val_ids and args.split_name == "train":
        vf = out / "val_identities.txt"
        if vf.exists():
            val_ids = set(read_list(vf))
        else:
            val_ids = set(rng.sample(ids, min(args.val_ids, len(ids))))
            out.mkdir(parents=True, exist_ok=True)
            vf.write_text("\n".join(sorted(val_ids)), encoding="utf-8")
        print(f"{len(val_ids)} identidades apartadas para validacion (nunca se entrena con ellas)")

    items = []  # (ruta_relativa_origen, ruta_destino)
    for i in ids:
        files = sorted(by_id[i])
        if args.max_per_id and len(files) > args.max_per_id:
            files = sorted(rng.sample(files, args.max_per_id))
        folder = "val" if i in val_ids else args.split_name
        items += [(f, str(out / folder / (strip_ext(f) + ".jpg"))) for f in files]
    print(f"{len(items)} imagenes a procesar con {args.workers} procesos")

    def tasks():
        for rel, dst in items:
            k = strip_ext(rel)
            yield (str(root / rel), dst, lms.get(k), bbs.get(k))

    # --- procesar
    counts, log_rows = Counter(), []
    with Pool(args.workers) as pool:
        it = pool.imap_unordered(work, tasks(), chunksize=64)
        try:
            from tqdm import tqdm
            it = tqdm(it, total=len(items), unit="img")
        except ImportError:
            pass
        for status, src in it:
            counts[status] += 1
            if status not in ("aligned", "exists"):
                log_rows.append((status, src))

    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"preprocess_log_{args.split_name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["status", "image"])
        w.writerows(log_rows)

    print("\nResumen:")
    for k in ("aligned", "bbox_fallback", "skipped", "no_image", "exists"):
        print(f"  {k:14s}: {counts[k]}")
    print(f"Log: {out / f'preprocess_log_{args.split_name}.csv'}")

    # --- rejilla visual (aleatoria) para inspeccion
    sample = [d for _, d in rng.sample(items, min(64, len(items))) if os.path.exists(d)]
    (out / "_check").mkdir(parents=True, exist_ok=True)
    make_grid(sample, out / "_check" / f"grid_{args.split_name}.jpg")
    make_grid(sample, out / "_check" / f"grid_{args.split_name}_guides.jpg", guides=True)
    print(f"Rejilla de verificacion en {out / '_check'}")


if __name__ == "__main__":
    main()
