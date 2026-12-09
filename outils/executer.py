"""Appel du pipeline dans un nouveau processus (test local de son propre code)."""
import importlib.util
import sys
from pathlib import Path

if __name__ == '__main__':
    pipeline, source, video, csv, masks = sys.argv[1:]
    path = Path(pipeline).resolve()
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location('submission_pipeline', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.process_video(source, video, csv, masks) is not True:
        raise RuntimeError('process_video doit retourner True.')
