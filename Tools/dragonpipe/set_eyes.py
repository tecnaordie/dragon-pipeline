"""Set both eyes + mouth in species/<sp>.json from by-eye numbers (symmetric, left eye = +x).
usage: py set_eyes.py <sp> <eyeSurfaceX,Y,Z> <axisX,Y,Z> <window_width_m> <gazeA,gazeB> <mouth_y> <mouth_z> [dark_thr=38]
eye surface point = middle of the opening on the surface (read on grid_probe headF/headS). target = that point + 0.07 along the axis
(render window centre), centre = point - 0.09 along the axis (initial sphere guess, refit in 02b/03). gaze = pupil offset in the eye view (m right, m up)."""
import sys, json, pathlib, numpy as np
f = pathlib.Path(__file__).resolve().parent / 'species' / (sys.argv[1] + '.json'); c = json.load(open(f))
P = np.array([float(v) for v in sys.argv[2].split(',')]); w = np.array([float(v) for v in sys.argv[3].split(',')]); w /= np.linalg.norm(w)
width = float(sys.argv[4]); ga, gb = [float(v) for v in sys.argv[5].split(',')]; my, mz = float(sys.argv[6]), float(sys.argv[7]); thr = float(sys.argv[8]) if len(sys.argv) > 8 else 38
R = lambda v: [round(float(x), 4) for x in v]
mir = lambda v: [-v[0], v[1], v[2]]
for side, sg in (('L', 1), ('R', -1)):
    ax = w.copy(); pt = P.copy()
    if sg < 0: ax[0] = -ax[0]; pt[0] = -pt[0]
    c['eyes'][side].update(center=R(pt - 0.09 * ax), axis=R(ax), target=R(pt + 0.07 * ax), width=width, dark_thr=thr, close_it=2, gaze_offset=[ga * sg, gb])
c['mouth'].update(target=[0, my, mz], crease_y_center=my)
json.dump(c, open(f, 'w'), indent=2); print('ok')
