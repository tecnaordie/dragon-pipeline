import sys
from pipeline import build, verify, refresh
for step in sys.argv[2:]:
    if step=='game':build()
    elif step=='hero':build(True)
    elif step=='refresh_game':refresh()
    elif step=='refresh_hero':refresh(True)
    elif step=='ground':
        from pipeline import ground_fit
        ground_fit()
    elif step=='source_hero':
        from source_hero import raw_body
        raw_body()
    elif step=='hero_face':
        from hero_face import render_face
        render_face()
    elif step=='panels':
        from panels import repair
        repair()
    elif step=='check':verify()
    elif step=='textures':
        from delivery import textures
        textures()
    elif step=='lod_check':
        from delivery import lod_check
        if not lod_check():raise SystemExit('Game LOD stretch gate failed')
    elif step=='sleep_contacts':
        from delivery import sleep_contacts
        sleep_contacts()
    elif step=='render':
        from render import sheets
        sheets()
    elif step=='fbx':
        from export import export
        export()
    elif step=='saddle_fit':
        from saddle_fit import fit_saddle
        fit_saddle()
    elif step=='proof':
        from proof import main as run_proof
        run_proof()
    else:raise ValueError(step)
