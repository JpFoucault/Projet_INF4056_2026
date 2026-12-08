"""Contrôle du format de remise INF4056.

Aucun import ni exécution de code étudiant. Une archive valide n'est PAS réputée sûre
pour une exécution sur l'hôte. Son exécution nécessite une isolation distincte.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path, PurePosixPath
import re
import stat
import unicodedata
import zipfile

MAX_FILES = 100
MAX_ARCHIVE_BYTES = 30 * 1024 * 1024
MAX_TOTAL_BYTES = 40 * 1024 * 1024
MAX_FILE_BYTES = 12 * 1024 * 1024
MAX_COMPRESSION_RATIO = 300
MANDATORY = {'pipeline.py', 'analyse.md', 'groupe.json'}
ALLOWED_RESOURCE_EXTENSIONS = {'.json','.txt','.npy','.npz','.png','.jpg','.jpeg'}
ALLOWED_PYTHON = {'.py'}
REQUIRED_ANALYSIS_SECTIONS = (
    'architecture', 'prétraitement', 'segmentation', 'suivi', 'expériences',
)
GROUP_PATTERN = re.compile(r'[A-Z]+(?:_[A-Z]+)*\Z')


def canon_surname(value: str) -> str:
    """Normalise pour un nom de fichier: 'Le Gall' -> 'LEGALL'."""
    value = value.replace('œ', 'oe').replace('Œ','OE').replace('æ','ae').replace('Æ','AE')
    value = unicodedata.normalize('NFKD', value).upper()
    return ''.join(c for c in value if 'A' <= c <= 'Z')


@dataclass
class Result:
    archive: str
    group: str | None = None
    valid: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    total_uncompressed_bytes: int = 0

    def finish(self) -> 'Result':
        self.valid = not self.errors
        return self


def _valid_path(name: str) -> str | None:
    if not name or '\\' in name or '\x00' in name or ':' in name:
        return 'chemin vide, Windows, NUL ou deux-points interdit'
    p = PurePosixPath(name)
    if name.startswith('/') or name.startswith('./') or any(x in ('', '..', '.') for x in name.rstrip('/').split('/')):
        return 'chemin absolu, relatif ambigu ou remontée de répertoire interdite'
    if any(part.startswith('.') for part in p.parts):
        return 'fichier/dossier caché interdit'
    if any(part.lower() in ('__pycache__','venv','.venv','site-packages') for part in p.parts):
        return 'répertoire technique interdit'
    if name.endswith('/'):
        return None
    if p.parts[0] == 'ressources':
        if len(p.parts) < 2 or p.suffix.lower() not in ALLOWED_RESOURCE_EXTENSIONS:
            return 'ressource non autorisée (extension ou emplacement)'
        return None
    if name in MANDATORY or name == 'README.md':
        return None
    if p.suffix.lower() == '.py':
        return None
    return 'fichier non autorisé (ni code .py, ni document requis, ni ressource)'


def _check_pipeline(source: bytes, errors: list[str]) -> None:
    try:
        tree = ast.parse(source.decode('utf-8-sig'),filename='pipeline.py')
    except (SyntaxError, UnicodeDecodeError) as e:
        errors.append(f'pipeline.py : syntaxe/encodage invalide : {e}')
        return
    defs = [n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name=='process_video']
    if len(defs) != 1:
        errors.append('pipeline.py doit définir une unique fonction process_video en première profondeur')
    else:
        node=defs[0]
        a=node.args
        if isinstance(node,ast.AsyncFunctionDef) or len(a.posonlyargs)+len(a.args)!=4 or a.vararg or a.kwarg or a.kwonlyargs:
            errors.append('process_video doit être synchrone et accepter exactement 4 arguments positionnels')
        if a.defaults:
            errors.append('process_video ne doit pas dépendre de paramètres par défaut')


def validate_archive(zip_path: Path) -> Result:
    zip_path=Path(zip_path)
    report=Result(archive=str(zip_path))
    if not zip_path.is_file():
        report.errors.append('archive ZIP absente')
        return report.finish()
    if zip_path.stat().st_size > MAX_ARCHIVE_BYTES:
        report.errors.append('taille ZIP supérieure à 30 Mio')
        return report.finish()
    report.group=zip_path.stem
    if not GROUP_PATTERN.fullmatch(report.group):
        report.errors.append('nom ZIP : noms de famille en majuscules ASCII, séparés par _, sans accent ni espace')
    if report.group and report.group.split('_') != sorted(report.group.split('_')):
        report.errors.append('nom ZIP : les noms de famille doivent être triés alphabétiquement')
    try:
        with zipfile.ZipFile(zip_path) as archive:
            infos=archive.infolist()
            if len(infos)>MAX_FILES:
                report.errors.append(f'archive contenant plus de {MAX_FILES} entrées')
            seen=set()
            paths=set()
            for entry in infos:
                name=entry.filename
                why=_valid_path(name)
                if why:
                    report.errors.append(f'{name!r} : {why}')
                folded=name.rstrip('/').casefold()
                if folded in seen:
                    report.errors.append(f'{name!r} : chemin dupliqué (sans tenir compte de la casse)')
                seen.add(folded)
                mode=(entry.external_attr >> 16) & 0xFFFF
                if stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR):
                    report.errors.append(f'{name!r} : lien symbolique ou type spécial interdit')
                if entry.flag_bits & 0x1:
                    report.errors.append(f'{name!r} : chiffrement ZIP interdit')
                if entry.file_size > MAX_FILE_BYTES:
                    report.errors.append(f'{name!r} : fichier décompressé > 12 Mio')
                if entry.file_size > 1_000_000 and entry.file_size/max(1,entry.compress_size) > MAX_COMPRESSION_RATIO:
                    report.errors.append(f'{name!r} : taux de compression suspect')
                report.total_uncompressed_bytes += entry.file_size
                if not entry.is_dir():
                    report.files.append(name)
                    paths.add(name)
            if report.total_uncompressed_bytes > MAX_TOTAL_BYTES:
                report.errors.append('taille cumulée décompressée > 40 Mio')
            for mandatory in sorted(MANDATORY - paths):
                report.errors.append(f'{mandatory} manquant à la racine du ZIP')
            if 'groupe.json' in paths:
                try:
                    group_json=json.loads(archive.read('groupe.json').decode('utf-8-sig'))
                    members=group_json.get('membres')
                    if not isinstance(members,list) or not 1 <= len(members) <= 10:
                        raise ValueError('membres doit être une liste de 1 à 10 personnes')
                    surnames=[]
                    for i,m in enumerate(members):
                        if not isinstance(m,dict) or not isinstance(m.get('nom'),str) or not isinstance(m.get('prenom'),str):
                            raise ValueError(f'membre {i}: champs nom et prenom requis (chaînes)')
                        if not m['nom'].strip() or not m['prenom'].strip():
                            raise ValueError(f'membre {i}: nom/prénom vides')
                        s=canon_surname(m['nom'])
                        if not s:
                            raise ValueError(f'membre {i}: nom non normalisable')
                        surnames.append(s)
                    if '_'.join(sorted(surnames)) != report.group:
                        report.errors.append('nom ZIP différent des noms normalisés et triés de groupe.json')
                except (ValueError,UnicodeDecodeError,KeyError,TypeError,OverflowError) as e:
                    report.errors.append(f'groupe.json invalide : {e}')
            if 'pipeline.py' in paths:
                _check_pipeline(archive.read('pipeline.py'),report.errors)
            for name in sorted(n for n in paths if n.endswith('.py') and n != 'pipeline.py'):
                try:
                    ast.parse(archive.read(name).decode('utf-8-sig'),filename=name)
                except (SyntaxError,UnicodeDecodeError) as e:
                    report.errors.append(f'{name}: syntaxe Python invalide : {e}')
            if 'analyse.md' in paths:
                try:
                    analysis=archive.read('analyse.md').decode('utf-8-sig').lower()
                    if len(analysis.strip())<350:
                        report.warnings.append('analyse.md très court : justification probablement insuffisante')
                    for section in REQUIRED_ANALYSIS_SECTIONS:
                        if section not in analysis:
                            report.warnings.append(f'analyse.md : section {section!r} non repérée')
                except UnicodeDecodeError as e:
                    report.errors.append(f'analyse.md non UTF-8 : {e}')
    except (OSError,zipfile.BadZipFile,RuntimeError,ValueError,EOFError) as e:
        report.errors.append(f'ZIP illisible : {e}')
    return report.finish()


def safe_extract(zip_path: Path, dest: Path, report: Result | None = None) -> Path:
    report=report or validate_archive(zip_path)
    if not report.valid:
        raise ValueError('extraction refusée : archive non conforme')
    dest=Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f'dossier destination non vide : {dest}')
    dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        for entry in archive.infolist():
            path=dest / entry.filename
            if entry.is_dir():
                path.mkdir(parents=True,exist_ok=True)
                continue
            path.parent.mkdir(parents=True,exist_ok=True)
            # Validation de nouveau sur le ZIP ouvert; lecture bornée par les limites précédentes.
            with archive.open(entry) as src, path.open('xb') as target:
                while True:
                    block=src.read(1024*1024)
                    if not block:
                        break
                    target.write(block)
    return dest


def main() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--json',type=Path,help='rapport JSON')
    p.add_argument('--extract',type=Path,help='extraire seulement si l’archive est conforme')
    args=p.parse_args()
    report=validate_archive(args.archive)
    print('CONFORME' if report.valid else 'NON CONFORME',':',args.archive.name)
    for line in report.errors: print('  ERREUR:',line)
    for line in report.warnings: print('  AVERTISSEMENT:',line)
    if args.json:
        args.json.parent.mkdir(parents=True,exist_ok=True)
        args.json.write_text(json.dumps(asdict(report),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if report.valid and args.extract:
        print('Extrait vers',safe_extract(args.archive,args.extract,report))
    return 0 if report.valid else 2


if __name__=='__main__':
    raise SystemExit(main())
