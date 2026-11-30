"""Fast grasp: run the validated stages of grasp_pool2.py (approach, beside, position, close, lift, hold)
in one ROS process, without per-stage restarts, 3 s start-up waits or camera snapshots.

The motion logic is the same as grasp_pool2.py. The holding verdict comes from the hand (see
vision/hand_holding.py): thumb pushing and at least two fingers stopped part-way under load.
Writes /nssr_sim/logs/pool2-closed-grip.json and pool2-held-grip.json (state only, no images), which the
delivery stage reads. Exit codes: 0 held, 2 empty or slipped hand (arm left at the lift pose), 1 error.
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import rclpy
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from sensor_msgs.msg import JointState
from geometry_msgs.msg import WrenchStamped
from std_msgs.msg import String
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from manipulation import Robot
from pick_sugar import Manipulator

LOGS = Path('/nssr_sim/logs')


def holding(hand):
    position, effort = hand.get('position', []), hand.get('effort', [])
    if len(position) < 6 or len(effort) < 6:
        return False
    loaded = sum(1 for i in range(4) if position[i] > .1 and effort[i] >= .4)
    # All four fingers loaded is a hold even with a weaker thumb (Wilton: thumb 0.48, 4 fingers loaded, was
    # judged empty and released mid-air, then fell over).
    return (effort[4] >= .5 and loaded >= 2) or (effort[4] >= .3 and loaded >= 4)


def neutral_both(robot, wait_sim):
    """Bring any non-neutral arm back to zero through the side (needed before turning the waist)."""
    for s in ('left', 'right'):
        a = Manipulator(robot, s)
        q = a.current()
        if np.max(abs(q)) <= .12:
            continue
        spread = np.zeros(7); spread[1] = 1.0 if s == 'left' else -1.0
        if np.dot(a.transform(q)[:3, 3], [0, 0, 1]) < 0:  # hand low: lift through the bent pose first
            clear = spread.copy(); clear[3] = -1.6
            a.move(clear, f'{s} arm to side', speed=.45)
        a.move(spread, f'{s} arm unfold', speed=.45)
        a.move(np.zeros(7), f'{s} arm neutral', speed=.45)


def main():
    plan = json.loads((LOGS / 'pool2-grasp-plan.json').read_text())['selected']
    if plan is None:
        raise RuntimeError('No selected grasp plan')
    rclpy.init(); robot = Robot(); side = plan['side']; state = {}; force = {}; task = {}
    robot.create_subscription(JointState, f'/inspire_hand/state/{side}_hand',
                              lambda m: state.update(position=list(m.position), effort=list(m.effort)), 10)
    robot.create_subscription(WrenchStamped, f'/arm_6dof_{side}',
                              lambda m: force.update(x=m.wrench.force.x, y=m.wrench.force.y, z=m.wrench.force.z), 10)
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    robot.create_subscription(String, '/sim/task', lambda m: task.update(json.loads(m.data)), qos)

    def wait_sim(seconds):
        start = robot.sim_time; deadline = time.monotonic() + 40
        while robot.sim_time - start < seconds:
            if time.monotonic() > deadline or time.monotonic() - robot.last_state > 8:
                raise RuntimeError('Simulator feedback stopped')
            robot.spin(.02)

    def record(label):
        (LOGS / f'{label}-grip.json').write_text(json.dumps({
            'stage': label, 'side': side, 'object': plan['object'], 'sim_time': robot.sim_time,
            'hand': state.copy(), 'wrist_force': force.copy(), 'tcp': arm.transform(arm.current()).tolist(),
            'joints': robot.joints.copy(), 'plan': plan}, indent=1))

    def stage(label):
        print(json.dumps({'stage': label, 'sim_time': round(robot.sim_time, 2)}), flush=True)

    try:
        deadline = time.monotonic() + 10
        while (not robot.joints or robot.sim_time is None or 'position' not in state or not task or not force):
            if time.monotonic() > deadline:
                raise RuntimeError('No live robot/hand/task feedback')
            robot.spin(.05)
        if task.get('task') not in ('sort2', 'sort3'):
            raise RuntimeError('Current task is not a sorting task')
        arm = Manipulator(robot, side)
        rotation = np.array(plan['rotation'])
        normal = np.array(plan['target']['support_normal_pelvis'])
        support = np.array(plan['target']['approximate_body_center_pelvis_m']) - normal * plan['target']['height_above_observed_table_m'] / 2

        stage('approach')
        target_waist = plan.get('waist_angle', 0.)
        if abs(robot.joints.get('body_yaw_joint', 0) - target_waist) > .012:
            neutral_both(robot, wait_sim)
            deadline = time.monotonic() + 20
            while abs(robot.joints.get('body_yaw_joint', 999) - target_waist) > .012:
                if time.monotonic() > deadline:
                    raise RuntimeError('Waist feedback did not reach target')
                robot.command('waist', {31: target_waist}, speed=.3); robot.spin(.05)
            wait_sim(.3)
        (LOGS / 'pool2-arm-start.json').write_text(json.dumps({'side': side, 'angles': arm.current().tolist()}))
        robot.command('head', {1: 0., 2: .65 if plan['target']['approximate_body_center_pelvis_m'][0] < .28 else .4,
                               3: -target_waist})
        robot.hand(plan.get('open_hand', [1., 1., 1., 1., .95, .12]), side)
        if np.dot(arm.transform(arm.current())[:3, 3] - support, normal) < .26:
            spread = arm.current(); spread[1] = 1.0 if side == 'left' else -1.0
            arm.move(spread, 'spread arm away from torso', speed=.5)
            fold = spread.copy(); fold[3] = -1.6
            arm.move(fold, 'raise forearm above table', speed=.5)
        arm.move(np.array(plan['q_above']), 'approach high beside object', speed=.45)

        for label, key, speed in (('beside', 'beside_tcp', .4), ('position', 'open_tcp', .25)):
            stage(label)
            target = np.array(plan.get(key, plan['grasp_tcp']))
            arm.cartesian(target, rotation, label, speed=speed)
            transform = arm.transform(arm.current())
            position_error = float(np.linalg.norm(transform[:3, 3] - target))
            rotation_error = float(np.linalg.norm(Rotation.from_matrix(rotation.T @ transform[:3, :3]).as_rotvec()))
            if .010 < position_error < .025 and rotation_error < .16:  # larger = real contact (palm on a cap: 4 cm); Beta: 1.3 cm, 0.124 rad
                # Arm stretched sideways sags under gravity after a fast move (Marc Anthony: 1.7 cm short,
                # shoulder 0.03 rad); one slow corrective move from where it is usually closes the gap.
                print(json.dumps({'stage': label, 'correction_from_m': round(position_error, 4)}), flush=True)
                arm.cartesian(target, rotation, label + ' correction', speed=.12)
                transform = arm.transform(arm.current())
                position_error = float(np.linalg.norm(transform[:3, 3] - target))
                rotation_error = float(np.linalg.norm(Rotation.from_matrix(rotation.T @ transform[:3, :3]).as_rotvec()))
            if position_error > .010 or rotation_error > .10:
                raise RuntimeError(f'Hand did not reach pose: {position_error:.4f} m, {rotation_error:.3f} rad')

        stage('close')
        path = np.array(plan['q_closure']); actual_path = [arm.current()]
        for planned in path[1:]:
            target_tcp = arm.transform(planned)[:3, 3]; previous = actual_path[-1]

            def residual(q, target_tcp=target_tcp, previous=previous):
                transform = arm.transform(q)
                return np.r_[transform[:3, 3] - target_tcp,
                             .2 * Rotation.from_matrix(rotation.T @ transform[:3, :3]).as_rotvec(), .001 * (q - previous)]
            solution = least_squares(residual, np.clip(previous, arm.low, arm.high), bounds=(arm.low, arm.high), max_nfev=120)
            if np.linalg.norm(residual(solution.x)[:6]) > .004 or np.max(abs(solution.x - previous)) > .22:
                raise RuntimeError('Closure cannot continue from actual arm configuration')
            actual_path.append(solution.x)
        contact_start = [None]

        def opposed_load():
            effort = state.get('effort', [])
            loaded = len(effort) == 6 and max(effort[:4]) > .25 and effort[4] > .20
            if not loaded:
                contact_start[0] = None; return False
            if contact_start[0] is None:
                contact_start[0] = robot.sim_time
            return robot.sim_time - contact_start[0] > .2
        arm.move(np.array(actual_path)[-1], 'close with contact-center compensation', speed=.15, settle=3.,
                 path=np.array(actual_path), hand_commands=(plan['closure_commands'], side),
                 stop_on_contact=opposed_load, min_duration=1.)
        record('pool2-closed')

        stage('lift')
        target = arm.transform(arm.current())[:3, 3] + normal * plan.get('lift_distance_m', .06)
        arm.cartesian(target, rotation, 'lift', speed=.4)
        wait_sim(.4)
        record('pool2-lift')
        wait_sim(.3)
        record('pool2-held')
        lift_hand = json.loads((LOGS / 'pool2-lift-grip.json').read_text())['hand']
        held = holding(lift_hand) and holding(state)
        (LOGS / 'pool2-grasp-verification.json').write_text(json.dumps({
            'object': plan['object'], 'planning_sim_time': plan['planning_sim_time'], 'success': held,
            'success_source': 'hand feedback (fast mode)', 'hand_holding': held,
            'stages': {'pool2-lift': {'hand': lift_hand}, 'pool2-held': {'hand': state.copy()}}}, indent=1))
        print(json.dumps({'object': plan['object'], 'held': held, 'sim_time': round(robot.sim_time, 2)}), flush=True)
        return 0 if held else 2
    except Exception:
        try:
            robot.save('pool2-fail-grasp')  # one camera snapshot at the failure, for diagnosis
        except Exception:
            pass
        raise
    finally:
        robot.destroy_node(); rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())
