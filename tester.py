"""Tester son pipeline sur le train ou le test ; scores uniquement sur le train."""
import argparse
import csv
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
NIVEAUX = ('easy', 'medium', 'hard')
FICHIERS = ('restored.mp4', 'centers.csv', 'instances.npz')


def check_environment():
    if sys.version_info[:2] != (3, 12):
        print(f'ATTENTION : Python 3.12 attendu, version actuelle {sys.version.split()[0]}.', flush=True)
    errors = []
    for line in (ROOT/'requirements-2026.txt').read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        name, expected = line.split('==')
        try:
            actual = version(name)
        except PackageNotFoundError:
            actual = 'absent'
        if actual != expected:
            errors.append(f'{name}: {actual} (attendu {expected})')
    if errors:
        raise RuntimeError('Versions incorrectes :\n' + '\n'.join(errors) + '\nRéinstaller requirements-2026.txt dans votre environnement.')


def evaluate_train(source, out, info):
    from outils.metriques import evaluate_scene
    # Adaptation au format interne de l'évaluateur, sans modifier les métriques.
    with tempfile.TemporaryDirectory() as directory:
        scene = Path(directory)
        (scene/'student').mkdir()
        (scene/'teacher').mkdir()
        shutil.copy2(source/'noisy.mp4', scene/'student/noisy.mp4')
        for name in ('clean.mp4', 'gt_centers.csv', 'gt_instances.npz', 'gt_details.csv'):
            shutil.copy2(source/name, scene/'teacher'/name)
        conf = {k: info[k] for k in ('width','height','frames','fps')}
        conf['objects'] = [{} for _ in range(info['object_count'])]
        (scene/'teacher/metadata.json').write_text(json.dumps({'configuration': conf}), encoding='utf-8')
        return evaluate_scene(scene, out)


def check_test(source, out, info):
    import imageio.v2 as imageio
    from outils.metriques import read_centers, read_masks
    t, h, w = (info[k] for k in ('frames','height','width'))
    centers, csv_ok, csv_reason = read_centers(out/'centers.csv', t, info['object_count'], w, h)
    _, mask_ok, mask_reason = read_masks(out/'instances.npz', (t,h,w), {i for _, i in centers} if csv_ok else None)
    try:
        with imageio.get_reader(str(out/'restored.mp4'), format='FFMPEG') as reader:
            if abs(float(reader.get_meta_data()['fps']) - info['fps']) > 0.05:
                raise ValueError('FPS incorrect')
            count = 0
            for frame in reader:
                if frame.shape != (h,w,3):
                    raise ValueError('Dimensions incorrectes')
                count += 1
                if count > t:
                    raise ValueError('Vidéo trop longue')
            if count != t:
                raise ValueError(f'{count} images au lieu de {t}')
        video_ok, video_reason = True, 'OK'
    except Exception as exc:
        video_ok, video_reason = False, str(exc)
    return dict(fully_valid=csv_ok and mask_ok and video_ok,
                csv=dict(reason=csv_reason), masks=dict(reason=mask_reason), video=dict(reason=video_reason))


def run(split, level):
    source = ROOT/'donnees'/split/level
    out = ROOT/'resultats'/split/level
    out.mkdir(parents=True, exist_ok=True)
    # Ne jamais réutiliser des sorties obsolètes.
    for name in FICHIERS + ('scores.json',):
        (out/name).unlink(missing_ok=True)
    info = json.loads((source/'info.json').read_text(encoding='utf-8'))
    before = time.monotonic()
    cmd = [sys.executable, str(ROOT/'outils/executer.py'), str(ROOT/'rendu/pipeline.py'),
           str(source/'noisy.mp4'), *(str(out/name) for name in FICHIERS)]
    print(f'\n{split}/{level} : traitement...', flush=True)
    subprocess.run(cmd, cwd=out, check=True)
    print(f'Exécution : {time.monotonic()-before:.1f} s.', flush=True)
    result = evaluate_train(source, out, info) if split == 'train' else check_test(source, out, info)
    print('CONFORME' if result['fully_valid'] else 'NON CONFORME')
    for key, label in [('video','Vidéo'),('csv','CSV'),('masks','Masques')]:
        print(f'  {label} : {result[key]["reason"]}')
    if split == 'train':
        row = {'niveau': level, 'conforme': result['fully_valid'],
               'score_global': result['quality'], 'restauration': result['restoration_quality'],
               'segmentation': result['segmentation_quality'], 'IoU_binaire': result['binary_iou'],
               'IoU_instances': result['instance_iou'], 'localisation': result['localization_quality'],
               'suivi': result['tracking_quality'], 'changements_ID': result['id_switches'],
               'gain_PSNR_dB': result['video'].get('gain_db')}
        for key, value in row.items():
            if isinstance(value, float):
                print(f'  {key} : {value:.3f}')
        print(f'  changements_ID : {row["changements_ID"]}')
        (out/'scores.json').write_text(json.dumps(row,indent=2)+'\n', encoding='utf-8')
    else:
        row = {'niveau': level, 'conforme': result['fully_valid']}
    print('Résultats :', out.relative_to(ROOT))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('jeu', choices=['train','test'], nargs='?', default='train')
    p.add_argument('niveau', choices=[*NIVEAUX,'all'], nargs='?', default='all')
    args = p.parse_args()
    try:
        check_environment()
        levels = NIVEAUX if args.niveau == 'all' else (args.niveau,)
        report = ROOT/'resultats'/args.jeu/'scores.csv'
        report.unlink(missing_ok=True)
        rows = [run(args.jeu, level) for level in levels]
        if args.jeu == 'train' and args.niveau == 'all':
            with report.open('w', newline='', encoding='utf-8') as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
            print(f'\nScore moyen train : {sum(row["score_global"] for row in rows)/len(rows):.3f}')
            print('Tableau récapitulatif :', report.relative_to(ROOT))
        if args.jeu == 'test':
            print('\nPas de score sur le test : les références ne sont pas distribuées.')
        return 0 if all(row['conforme'] for row in rows) else 1
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        print(f'ERREUR : {exc}', file=sys.stderr)
        return 1

if __name__ == '__main__':
    sys.exit(main())
