"""Créer et vérifier le ZIP de remise, ou vérifier une archive existante."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile
from outils.validation import canon_surname, validate_archive

ROOT = Path(__file__).resolve().parent


def show(report):
    print('CONFORME' if report.valid else 'NON CONFORME', ':', Path(report.archive).name)
    for msg in report.errors:
        print('  ERREUR :', msg)
    for msg in report.warnings:
        print('  AVERTISSEMENT :', msg)
    return report.valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', nargs='?', type=Path, help='ZIP existant à vérifier (facultatif)')
    args = parser.parse_args()
    if args.archive is not None:
        return 0 if show(validate_archive(args.archive)) else 1
    folder = ROOT/'rendu'
    try:
        members = json.loads((folder/'groupe.json').read_text(encoding='utf-8-sig'))['membres']
        names = [canon_surname(m['nom']) for m in members]
        if not names or any(not n for n in names):
            raise ValueError('Renseigner les noms et prénoms dans rendu/groupe.json.')
        name = '_'.join(sorted(names)) + '.zip'
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory)/name
            with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
                for path in sorted(folder.rglob('*')):
                    rel = path.relative_to(folder)
                    if '__pycache__' in rel.parts or path.suffix == '.pyc':
                        continue
                    if path.is_symlink():
                        raise ValueError(f'Lien symbolique interdit : {rel}')
                    if path.is_file():
                        z.write(path,rel.as_posix())
            if not show(validate_archive(archive)):
                return 1
            shutil.copy2(archive, ROOT/name)
        print('Archive à déposer sur Moodle :', name)
        return 0
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print('NON CONFORME :', exc, file=sys.stderr)
        return 1

if __name__ == '__main__':
    sys.exit(main())
