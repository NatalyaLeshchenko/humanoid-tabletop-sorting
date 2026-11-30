"""Fast mode: held-object geometry for tray placement from the observed target (no extra YOLO pass).

The object moves with the hand: its centre now = observed centre + (held TCP - closed TCP). Its extent is the
observed footprint (box with the observed yaw, or a cylinder when no yaw is stable) and height.
Writes /nssr_sim/logs/pool2-held-payload.json in the format of vision/held_payload_geometry.py.
"""
import json
from pathlib import Path
import numpy as np

LOGS = Path('/nssr_sim/logs')


def main():
    plan = json.loads((LOGS / 'pool2-grasp-plan.json').read_text())['selected']
    closed = np.array(json.loads((LOGS / 'pool2-closed-grip.json').read_text())['tcp'])
    held = np.array(json.loads((LOGS / 'pool2-held-grip.json').read_text())['tcp'])
    t = plan['target']
    normal = np.array(t['support_normal_pelvis']); height = float(t['height_above_observed_table_m'])
    center = np.array(t['approximate_body_center_pelvis_m']) + (held[:3, 3] - closed[:3, 3])
    small, large = sorted(t['visible_footprint_dimensions_m'])
    x = np.array([1., 0, 0]); x -= normal * (x @ normal); x /= np.linalg.norm(x)
    if t.get('yaw_deg_mod_180') is not None:
        a = np.deg2rad(t['yaw_deg_mod_180']); ax = np.cos(a) * x + np.sin(a) * np.cross(normal, x)
    else:
        ax = x; small = large
    ay = np.cross(normal, ax)
    points = [center + ax * u * large / 2 + ay * v * small / 2 + normal * w * height / 2
              for u in (-1, 0, 1) for v in (-1, 0, 1) for w in (-1, -.5, 0, .5, 1)]
    inverse = np.linalg.inv(held)
    to_tcp = lambda p: inverse[:3, :3] @ p + inverse[:3, 3]
    out = {'object': plan['object'], 'planning_sim_time': plan['planning_sim_time'], 'source_camera': 'observation',
           'center_pelvis_m': center.tolist(), 'center_in_tcp_m': to_tcp(center).tolist(),
           'points_in_tcp_m': [to_tcp(p).tolist() for p in points],
           'visible_dimensions_m': [small, large, height], 'down_extent_m': height / 2 + .01,
           'limitations': 'Observed footprint and height carried with the hand; not re-measured while held.'}
    (LOGS / 'pool2-held-payload.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ('object', 'center_pelvis_m', 'visible_dimensions_m', 'down_extent_m')}), flush=True)


if __name__ == '__main__':
    main()
