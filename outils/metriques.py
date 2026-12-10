"""Calcul des métriques du projet INF4056.
"""
from __future__ import annotations
import csv, json, math, zipfile
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from scipy.optimize import linear_sum_assignment


def bound(v: float) -> float:
    return float(np.clip(v, 0.0, 1.0)) if math.isfinite(v) else 0.0

def read_centers(path: Path, count_frames: int, expected_objects: int, w: int, h: int) -> tuple[dict, bool, str]:
    if not path.is_file():
        return {}, False, "CSV absent"
    try:
        # Cap raisonnable pour éviter les rendus manifestement anormaux.
        if path.stat().st_size > 5_000_000:
            return {}, False, "CSV trop volumineux"
        with path.open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != ["frame", "id", "x", "y"]:
                return {}, False, "En-tête attendu: frame,id,x,y"
            rows = {}
            all_ids = set()
            for r in reader:
                t, ident = int(r["frame"]), int(r["id"])
                x, y = float(r["x"]), float(r["y"])
                if not (0 <= t < count_frames and ident >= 1 and math.isfinite(x) and math.isfinite(y)):
                    return {}, False, "Frame, ID ou coordonnées invalides"
                if not ((x == -1.0 and y == -1.0) or (0 <= x < w and 0 <= y < h)):
                    if not 0 <= x < w :
                        print("1")
                    if not 0 <= y < h :
                        print("2")
                    return {}, False, f"Positions hors image ou sentinelle incorrecte t:{t} id:{ident} x:{x} y:{y}, w:{w}, h:{h}"

                key = (t, ident)
                if key in rows:
                    return {}, False, "Couple (frame,id) dupliqué"
                rows[key] = np.array([x, y], dtype=float)
                all_ids.add(ident)
            if len(all_ids) != expected_objects or len(rows) != count_frames * expected_objects:
                return {}, False, f"Attendu: {expected_objects} IDs et {count_frames * expected_objects} lignes"
            return rows, True, "OK"
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return {}, False, f"CSV illisible: {exc}"

def read_masks(path: Path, expected_shape: tuple, permitted_ids: set[int] | None) -> tuple[np.ndarray | None, bool, str]:
    if not path.is_file():
        return None, False, "Masques absents"
    try:
        if path.stat().st_size > 250_000_000:
            return None, False, "NPZ trop volumineux"
        # Vérification des tailles décompressées AVANT np.load (défense contre les zip bombs).
        with zipfile.ZipFile(path) as src:
            entries=[item for item in src.infolist() if not item.is_dir()]
            if len(entries)!=1 or entries[0].filename!='instances.npy':
                return None,False,"NPZ attendu: unique tableau instances"
            expected_bytes=int(np.prod(expected_shape))*8 + 8192
            if entries[0].file_size > expected_bytes:
                return None,False,"Tableau NPZ décompressé trop volumineux"
        with np.load(path, allow_pickle=False) as data:
            if "instances" not in data.files:
                return None, False, "Clé NPZ 'instances' absente"
            masks = data["instances"]
        if masks.shape != expected_shape or not np.issubdtype(masks.dtype, np.integer):
            return None, False, f"Masques: forme {masks.shape}, type {masks.dtype}, expected : {expected_shape}"
        if masks.min() < 0 or masks.max() > 65535:
            return None, False, "Valeurs d'étiquettes invalides"
        labels = set(int(v) for v in np.unique(masks)) - {0}
        if permitted_ids is not None and not labels.issubset(permitted_ids):
            return None, False, "Les IDs des masques diffèrent des IDs du CSV"
        return masks, True, "OK"
    except (OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile) as exc:
        return None, False, f"Masques illisibles: {exc}"

def video_errors(clean_path: Path, noisy_path: Path, restored_path: Path,
                expected_shape: tuple[int, int, int], expected_fps: float) -> dict:
    if not restored_path.is_file():
        return dict(valid=False, reason="Vidéo restaurée absente", quality=0.0)
    if restored_path.stat().st_size > 500_000_000:
        return dict(valid=False, reason="Vidéo restaurée trop volumineuse", quality=0.0)
    try:
        clean = imageio.get_reader(str(clean_path), format="FFMPEG")
        noisy = imageio.get_reader(str(noisy_path), format="FFMPEG")
        pred = imageio.get_reader(str(restored_path), format="FFMPEG")
        try:
            fps = float(pred.get_meta_data()["fps"])
            if abs(fps - expected_fps) > 0.05:
                return dict(valid=False, reason=f"FPS incorrect: {fps}", quality=0.0)
            nt, h, w = expected_shape
            sse_in = 0.0
            sse_out = 0.0
            for t in range(nt):
                a = np.asarray(clean.get_data(t))
                b = np.asarray(noisy.get_data(t))
                c = np.asarray(pred.get_data(t))
                if a.shape != (h, w, 3) or b.shape != (h, w, 3) or c.shape != (h, w, 3):
                    return dict(valid=False, reason=f"Dimensions incorrectes à la frame {t}", quality=0.0)
                ref = a.astype(np.float32)
                sse_in += float(np.sum((ref - b.astype(np.float32))**2, dtype=np.float64))
                sse_out += float(np.sum((ref - c.astype(np.float32))**2, dtype=np.float64))
            # get_data(nt) vérifie strictement l'absence de frame supplémentaire.
            try:
                pred.get_data(nt)
                return dict(valid=False, reason="Vidéo plus longue que la référence", quality=0.0)
            except IndexError:
                pass
            n = nt * h * w * 3
            mse_in, mse_out = sse_in/n, sse_out/n
            psnr_in = 10 * math.log10(255**2/mse_in) if mse_in else None
            psnr_out = 10 * math.log10(255**2/mse_out) if mse_out else None
            # +1 pour gérer les zéros sans infini; gains <0 = aucun crédit de restauration.
            gain_db = 10 * math.log10((sse_in + 1.0)/(sse_out + 1.0))
            return dict(valid=True, reason="OK", fps=fps, psnr_input_db=psnr_in,
                        psnr_output_db=psnr_out, gain_db=gain_db,
                        quality=bound(gain_db/6.0))
        finally:
            clean.close()
            noisy.close()
            pred.close()
    except (OSError, ValueError, IndexError, RuntimeError, EOFError) as exc:
        return dict(valid=False, reason=f"MP4 illisible ou nombre de frames incorrect: {exc}", quality=0.0)

def pairwise_mask_iou(gt: np.ndarray, predicted: np.ndarray | None,
                    gt_ids: list[int], pred_ids: list[int]) -> tuple[np.ndarray, float]:
    g_count, p_count = len(gt_ids), len(pred_ids)
    if predicted is None or not p_count:
        return np.zeros((g_count, p_count)), 0.0
    # Renumérotation dense des labels pour éviter un bincount gigantesque pour de grands IDs.
    g_coded = np.zeros_like(gt, dtype=np.int16)
    p_coded = np.zeros_like(gt, dtype=np.int16)
    for i, ident in enumerate(gt_ids, 1):
        g_coded[gt == ident] = i
    for i, ident in enumerate(pred_ids, 1):
        p_coded[predicted == ident] = i
    nb = p_count + 1
    table = np.bincount((g_coded.astype(np.int32) * nb + p_coded).ravel(),
                        minlength=(g_count + 1)*nb).reshape(g_count + 1, nb)
    overlap = table[1:, 1:].astype(float)
    totals_gt = table[1:,:].sum(axis=1).astype(float)
    totals_pr = table[:,1:].sum(axis=0).astype(float)
    union = totals_gt[:, None] + totals_pr[None,:] - overlap
    iou = np.divide(overlap, union, out=np.zeros_like(overlap), where=union>0)
    bin_iou = float(overlap.sum() / max(1, totals_gt.sum()+totals_pr.sum()-overlap.sum()))
    return iou, bin_iou

def score_tracking(gt_centers: dict, vis: dict, student: dict, gt_ids: list[int],
                pred_ids: list[int], diagonal: float) -> tuple[np.ndarray, dict]:
    eligible = [(t,g) for t,g in sorted(gt_centers) if vis.get((t,g),0.0) >= 0.25]
    n = len(eligible)
    threshold = max(8.0, 0.08*diagonal)
    pair = np.zeros((len(gt_ids),len(pred_ids)), dtype=float)
    for gi,g in enumerate(gt_ids):
        active = [t for t,gg in eligible if gg==g]
        for pj,p in enumerate(pred_ids):
            value = 0.0
            for t in active:
                center = student.get((t,p))
                if center is not None and np.all(center>=0):
                    d = float(np.linalg.norm(center-gt_centers[(t,g)]))
                    value += max(0.0, 1.0-d/threshold)
            pair[gi,pj] = value/max(1,len(active))
    return pair, dict(eligible_count=n, threshold_px=threshold)

def evaluate_scene(scene_dir: Path, output_dir: Path) -> dict:
    teacher = scene_dir/'teacher'
    student = scene_dir/'student'
    meta = json.loads((teacher/'metadata.json').read_text(encoding='utf-8'))
    conf = meta['configuration']
    t, h, w = int(conf['frames']), int(conf['height']), int(conf['width'])
    n_expected = len(conf['objects'])
    fps = float(conf['fps'])
    with np.load(teacher/'gt_instances.npz',allow_pickle=False) as ref_masks:
        gt_vis = np.asarray(ref_masks['instances_visible'])
    if gt_vis.shape != (t,h,w):
        raise ValueError('GT masques incohérent')
    gt_centers = {}
    with (teacher/'gt_centers.csv').open(newline='',encoding='utf-8') as file:
        for row in csv.DictReader(file):
            gt_centers[int(row['frame']), int(row['id'])] = np.array([float(row['x']),float(row['y'])])
    visibility = {}
    with (teacher/'gt_details.csv').open(newline='',encoding='utf-8') as file:
        for row in csv.DictReader(file):
            visibility[int(row['frame']),int(row['id'])] = float(row['visible_fraction'])
    gt_ids = sorted({ident for _,ident in gt_centers})
    centers, csv_ok, csv_reason = read_centers(output_dir/'centers.csv',t,n_expected,w,h)
    pred_ids = sorted({ident for _,ident in centers}) if csv_ok else []
    masks, mask_ok, mask_reason = read_masks(output_dir/'instances.npz',(t,h,w),set(pred_ids) if csv_ok else None)
    vid = video_errors(teacher/'clean.mp4',student/'noisy.mp4',output_dir/'restored.mp4',(t,h,w),fps)
    mask_pair, binary_iou = pairwise_mask_iou(gt_vis,masks if mask_ok else None,gt_ids,pred_ids)
    track_pair, diagnostics = score_tracking(gt_centers,visibility,centers if csv_ok else {},gt_ids,pred_ids,float(np.hypot(h,w)))
    # Une seule correspondance des identifiants pour les masques ET les trajectoires.
    if pred_ids:
        joint = 0.50*mask_pair + 0.50*track_pair if mask_ok else track_pair
        gi, pj = linear_sum_assignment(-joint)
        mapping = {gt_ids[i]: pred_ids[j] for i,j in zip(gi,pj)}
    else:
        mapping = {}
    instance = float(np.mean([mask_pair[i,pred_ids.index(mapping[g])] if g in mapping and mask_ok else 0.0
                            for i,g in enumerate(gt_ids)])) if gt_ids else 0.0
    seg_score = (binary_iou+instance)/2 if mask_ok else 0.0
    loc_values=[]
    correct_id_frames=0
    switches=0
    last_nearest={}
    eligible=0
    detected=0
    for t0,g in sorted(gt_centers):
        if visibility.get((t0,g),0) < 0.25:
            continue
        eligible += 1
        p = mapping.get(g)
        point = centers.get((t0,p)) if p is not None else None
        threshold = diagnostics['threshold_px']
        if point is not None and np.all(point>=0):
            d = float(np.linalg.norm(point-gt_centers[t0,g]))
            loc_values.append(max(0.0, 1.0-d/threshold))
            if d < threshold: detected+=1
        else:
            loc_values.append(0.0)
        # Diagnostic de switches : ID du prédicteur le plus proche de la GT (gated).
        competitors=[]
        for q in pred_ids:
            v=centers.get((t0,q))
            if v is not None and np.all(v>=0):
                d=float(np.linalg.norm(v-gt_centers[t0,g]))
                if d<threshold:
                    competitors.append((d,q))
        if competitors:
            nearest=min(competitors)[1]
            correct_id_frames += int(nearest==p)
            if g in last_nearest and t0-last_nearest[g][0] <= 3 and nearest!=last_nearest[g][1]:
                switches+=1
            last_nearest[g]=(t0,nearest)
    localization = float(np.mean(loc_values)) if loc_values else 0.0
    track_quality = correct_id_frames/max(1,eligible)
    full_quality = .10*vid['quality']+.30*seg_score+.40*localization+.20*track_quality
    return dict(scene=scene_dir.name, quality=bound(full_quality),
                restoration_quality=vid['quality'], segmentation_quality=seg_score,
                localization_quality=localization, tracking_quality=track_quality,
                binary_iou=binary_iou if mask_ok else 0.0,
                instance_iou=instance, eligible_object_frames=eligible, localized_object_frames=detected,
                id_switches=switches, mapping_gt_to_student=mapping,
                video=vid, csv=dict(valid=csv_ok,reason=csv_reason),
                masks=dict(valid=mask_ok,reason=mask_reason),
                fully_valid=bool(csv_ok and mask_ok and vid['valid']))
