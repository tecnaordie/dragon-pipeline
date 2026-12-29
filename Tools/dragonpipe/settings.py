"""Validated project-local configuration used by Python and headless Blender."""
import json
import os
from pathlib import Path
import re
import shutil

SCRIPTS = Path(__file__).resolve().parent
PROJECT = SCRIPTS.parents[1]
SPECIES = os.environ['DRAGONPIPE_SPECIES']
if not re.fullmatch(r'[a-z0-9]+(?:_[a-z0-9]+)+', SPECIES):
    raise ValueError('Expected a species_age identifier')
CFG = json.loads((SCRIPTS / 'species' / (SPECIES + '.json')).read_text(encoding='utf8'))
ROOT = (PROJECT / 'work' / SPECIES).resolve()
SRC, REF, WORK, OUT = [(PROJECT / CFG[key]).resolve() for key in ('src', 'ref', 'work_dir', 'out_dir')]
QA = ROOT / 'qa'
if not all(ROOT in p.parents for p in (WORK, OUT)) or WORK == OUT:
    raise ValueError('Work and output must be separate species-local directories')
if any(p == SRC or p in SRC.parents for p in (ROOT, WORK, OUT)):
    raise ValueError('The source must be outside the output tree')
if CFG['facing'] != '+Z':
    raise ValueError('The solver requires a +Z-facing Y-up source')
GROUND, FINGERS, NAME = CFG['ground_y'], CFG['wing_fingers'], CFG['name']
BLENDER = os.environ.get('BLENDER') or shutil.which('blender') or 'blender'

