"""Holding check from the hand itself; it decides together with (and overrides) the camera label check.

Holding = after lift and after hold the thumb still pushes (effort >= 0.5) and at least two of the four
fingers stopped part-way (position > 0.1) under load (effort >= 0.4). Empty or slipped grasps close the
fingers fully (position ~0.01) with low effort. Checked against every logged attempt: real holds
(Wilton, Beta Glucan, mouse) pass; empty ones (dropped Wilton, cable, and both Deskstar attempts that the
camera check wrongly reported as lifted) fail. The verification file is updated to the hand's verdict.
Exit 0 if holding, 1 otherwise.
"""
import json
import bootstrap

logs = bootstrap.ROOT.parent / 'nssr-uwt-polygon/logs'


def holding(hand):
    position, effort = hand.get('position', []), hand.get('effort', [])
    if len(position) < 6 or len(effort) < 6:
        return False
    loaded = sum(1 for i in range(4) if position[i] > .1 and effort[i] >= .4)
    return effort[4] >= .5 and loaded >= 2


def main():
    path = logs / 'pool2-grasp-verification.json'
    report = json.loads(path.read_text())
    stages = report.get('stages', {})
    hand = all(holding(stages.get(s, {}).get('hand', {})) for s in ('pool2-lift', 'pool2-held'))
    camera = bool(report.get('success'))
    report['camera_success'] = camera
    report['hand_holding'] = hand
    report['success'] = hand
    report['success_source'] = 'hand feedback' + (' + camera' if camera and hand else '')
    path.write_text(json.dumps(report, indent=2))
    if hand:
        print('[holding] fingers and thumb are loaded after lift and hold' + ('' if camera else ' (camera check was inconclusive)'))
        return 0
    print('[holding] hand is empty or slipped' + (' (camera check wrongly reported a lift)' if camera else ''))
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
