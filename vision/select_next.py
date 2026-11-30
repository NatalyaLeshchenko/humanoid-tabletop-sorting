"""Pick the next object to sort from a fused observation; prints its name or nothing.

Order is by grasp reliability of the geometric profile (not by object name): upright containers
(side enclosure) first, then low flat objects (top pinch), then tall boxes (edge pinch), then loops
(local patches). Objects already attempted and objects lying in a side tray are skipped.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'windows'))
from grasp_policy import select_profile  # noqa: E402

# flat_pinch (the mouse) is held 0 times in 5 fast-mode attempts: only at the end, with the other hard shapes
PRIORITY = {'upright_enclosure': 0, 'flat_pinch': 2, 'upper_edge_pinch': 2}
TRAY_Y = .5  # trays stand at |y| ~ 0.69 m beside the table; table objects are within ~0.45 m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fused', type=Path)
    parser.add_argument('--skip', nargs='*', default=[])
    parser.add_argument('--task', type=Path, help='/sim/task JSON; objects whose tray is not a supported side tray are skipped')
    parser.add_argument('--try-hard', action='store_true',
        help='also attempt tall-box edge pinches and cable loops (unreliable so far: often 0 points, risk of -10)')
    args = parser.parse_args()
    data = json.loads(args.fused.read_text())
    task = json.loads(args.task.read_text()) if args.task else None
    ranked = []
    for o in data['objects']:
        if o['name'] in args.skip or not o.get('repeatability_check_passed'):
            continue
        x, y, _ = o['approximate_body_center_pelvis_m']
        if abs(y) > TRAY_Y:
            continue
        if task is not None:
            tray = task.get('categories', {}).get(o.get('category'))
            if tray not in ('tray_left', 'tray_right') or task.get('trays', {}).get(tray) not in ('red', 'blue'):
                continue  # delivery handles the two side trays (red/blue) only
        try:
            family = select_profile(o).family
        except ValueError:
            continue
        rank = 3 if o.get('local_grasp_patches') else PRIORITY.get(family, 3)
        if family == 'flat_pinch' and not o.get('local_grasp_patches'):
            continue  # the mouse: never held in 5 attempts; its time goes to the jars
        if rank >= 2 and not args.try_hard:
            continue  # leaving an object untouched scores 0; a failed attempt costs time and may cost -10
        ranked.append((rank, x * x + y * y, o['name']))
    if ranked:
        print(min(ranked)[2])


if __name__ == '__main__':
    main()
