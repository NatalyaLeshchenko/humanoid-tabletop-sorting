"""Fast delivery: execute the delivery plan from deliver_pool2.py ('plan' stage) in one ROS process.

Stages: raise, transfer, place (wrist-load guard against payload loss), release, withdraw (reverse place),
return (reverse transfer), waist neutral, park the arm beside the table. No camera snapshots; the next
observation and the self-check judge the tray. On a carry failure the hand is opened where it is, the arm
retraces the planned route and parks (exit 3). Exit 0 when the object was released at the planned pose.
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import rclpy
from sensor_msgs.msg import JointState
from geometry_msgs.msg import WrenchStamped
from manipulation import Robot
from pick_sugar import Manipulator, FAST
from grasp_feedback import PayloadGuard

LOGS = Path('/nssr_sim/logs')


def main():
    grasp = json.loads((LOGS / 'pool2-grasp-plan.json').read_text())['selected']
    plan = json.loads((LOGS / 'pool2-delivery-plan.json').read_text())
    if plan['planning_sim_time'] != grasp['planning_sim_time']:
        raise RuntimeError('Delivery plan belongs to another grasp')
    held = json.loads((LOGS / 'pool2-held-grip.json').read_text())
    side = grasp['side']
    rclpy.init(); r = Robot(); force = {}; hand = {}
    r.create_subscription(WrenchStamped, '/arm_6dof_' + side, lambda m: force.update(
        values=[m.wrench.force.x, m.wrench.force.y, m.wrench.force.z], time=r.sim_time), 10)
    r.create_subscription(JointState, '/inspire_hand/state/' + side + '_hand', lambda m: hand.update(effort=list(m.effort)), 10)
    try:
        deadline = time.monotonic() + 10
        while 'body_yaw_joint' not in r.joints or r.sim_time is None or 'values' not in force:
            if time.monotonic() > deadline:
                raise RuntimeError('No live joint/wrist feedback')
            r.spin(.05)
        arm = Manipulator(r, side)
        names = ['body_yaw_joint'] + arm.names
        low = np.r_[-2.8, arm.low]; high = np.r_[2.95, arm.high]
        current = lambda: np.array([r.joints[n] for n in names])

        def move(path, label, speed=.35, guarded=False):
            speed = min(.6, speed * FAST)
            path = np.array(path)
            if np.max(abs(current() - path[0])) > .06:
                raise RuntimeError(f'{label}: robot differs from planned start')
            lengths = np.max(abs(np.diff(path, axis=0)), axis=1); cum = np.r_[0., np.cumsum(lengths)]
            duration = max(1., 1.875 * cum[-1] / speed)
            begin = r.sim_time; previous = begin; bias = np.zeros(8); wall = time.monotonic() + max(100, duration * 4)
            guard = PayloadGuard([held['wrist_force'][a] for a in ('x', 'y', 'z')]) if guarded else None
            print(json.dumps({'stage': label, 'duration': round(duration, 1), 'sim_time': round(r.sim_time, 2)}), flush=True)
            while r.sim_time - begin < duration + 3:
                if time.monotonic() > wall or time.monotonic() - r.last_state > 8:
                    raise RuntimeError('Feedback stopped')
                if guard is not None and guard.update(r.sim_time, force['values'], hand.get('effort', [])):
                    raise RuntimeError(f'{label}: payload loss suspected (wrist load fell, fingers unloaded)')
                if r.sim_time - begin > duration + .3 and np.max(abs(path[-1] - current())) < .004:
                    break
                u = min(1., (r.sim_time - begin) / duration); blend = u ** 3 * (10 - 15 * u + 6 * u * u)
                s = blend * cum[-1]; j = min(max(0, np.searchsorted(cum, s, side='right') - 1), len(path) - 2)
                f = (s - cum[j]) / max(lengths[j], 1e-12); target = path[j] + f * (path[j + 1] - path[j])
                dt = min(.05, max(0., r.sim_time - previous)); previous = r.sim_time
                bias = np.clip(bias + 1.6 * (target - current()) * dt, -.25, .25)
                if np.max(abs(target - current())) > .16:
                    fixed = current()
                    r.command('waist', {31: fixed[0]}, speed=.2)
                    r.command('arm', {arm.motor_start + i: v for i, v in enumerate(fixed[1:])}, speed=.2)
                    raise RuntimeError(f'{label}: excess tracking error (blocked)')
                command = np.clip(target + bias, low, high)
                r.command('waist', {31: command[0]}, speed=.5)
                r.command('arm', {arm.motor_start + i: v for i, v in enumerate(command[1:])}, speed=.65)
                r.spin(.02)
            error = float(np.max(abs(current() - path[-1])))
            if error > .04:
                raise RuntimeError(f'{label}: goal error {error:.3f} rad')

        def open_hand(seconds):
            r.hand(grasp.get('open_hand', [1., 1., 1., 1., .95, .12]), side)
            start = r.sim_time
            while r.sim_time - start < seconds:
                r.spin(.02)
            (LOGS / 'pool2-delivery-released-state.json').write_text(json.dumps({'sim_time': r.sim_time, 'joints': r.joints}))

        def park():
            # Waist back to 0 and arm to the clear pose in one move (two separate moves took ~15 s sim).
            clear = np.zeros(7); clear[1] = 1.0 if side == 'left' else -1.0; clear[3] = -1.6
            r.command('head', {1: 0., 2: .4, 3: 0.})
            try:
                move([current(), np.r_[0., clear]], 'waist neutral + park arm beside the table', .45)
            except RuntimeError:
                q = current()
                if abs(q[0]) > .01:
                    neutral = q.copy(); neutral[0] = 0.
                    move([q, neutral], 'waist neutral', .3)
                arm.move(clear, 'park arm beside the table', speed=.45)

        stages = plan['stages']
        reached = None
        try:
            for reached in ('raise', 'transfer', 'place'):
                move(stages[reached], reached, guarded=True)
        except RuntimeError as error:
            print(json.dumps({'carry_failed': str(error)}), flush=True)
            try:
                r.save('pool2-fail-carry')  # camera snapshot at the failure, for diagnosis
            except Exception:
                pass
            route = np.concatenate([np.array(stages[s]) for s in ('raise', 'transfer', 'place')])
            k = int(np.argmin(np.max(abs(route - current()), axis=1)))
            back = route[:k + 1][::-1].copy(); back[0] = current()
            # Object centre (observed payload, carried with the hand) already above the tray: release it there
            # (Beta Glucan: shoulder sagged 0.13 rad at the transfer end above the tray; opening dropped it in).
            over_tray = False
            try:
                tcp = arm.transform(current()[1:])
                held_center = tcp[:3, :3] @ np.array(plan['payload']['center_in_tcp_m']) + tcp[:3, 3]
                tray_offset = held_center - np.array(plan['tray']['center_floor_pelvis_m'])
                over_tray = bool(abs(tray_offset[0]) < .125 and abs(tray_offset[1]) < .15)  # tray 0.22 x 0.32; Beta fell in from -0.118
                print(json.dumps({'held_center_minus_tray': [round(float(v), 3) for v in tray_offset], 'over_tray': over_tray}), flush=True)
            except Exception as problem:  # never let the diagnosis stop the recovery (numpy bool once did)
                print(json.dumps({'over_tray_check_failed': str(problem)}), flush=True)
            put_back = not over_tray and reached in ('raise', 'transfer') and 'payload loss' not in str(error)
            if not put_back:
                open_hand(1.)  # over the tray (or already empty): let it go here
            try:
                if len(back) > 1:
                    move(back, 'retrace', .3)
                if put_back:
                    # Still holding it away from the tray: set it down where it was picked up instead of
                    # dropping it on the table (-10). Lift pose -> closed pose (same waist), open, back up.
                    closed = json.loads((LOGS / 'pool2-closed-grip.json').read_text())['joints']
                    down = np.array([closed.get(n, v) for n, v in zip(names, current())])
                    move([current(), down], 'set back down', .2)
                    open_hand(1.)
                    move([current(), np.array(stages['raise'])[0]], 'hand up', .3)
            except Exception as again:
                print(json.dumps({'put_back_failed': str(again)}), flush=True)
                open_hand(1.)
            try:
                # The hand is now just above the table: go straight up before parking. Parking from here in one
                # joint move swept the arm through the tall Deskstar box next to Wilton and knocked it over.
                up = arm.transform(arm.current())
                arm.cartesian(up[:3, 3] + np.array(plan['normal']) * .20, up[:3, :3], 'lift open hand clear of the table', speed=.4)
            except Exception as again:
                print(json.dumps({'lift_clear_failed': str(again)}), flush=True)
            park()
            return 3
        open_hand(1.)
        place = np.array(stages['place'])[::-1].copy(); place[0] = current()
        move(place, 'withdraw', .3)
        move(np.array(stages['transfer'])[::-1], 'return', .4)
        park()
        print(json.dumps({'delivered': grasp['object'], 'sim_time': round(r.sim_time, 2)}), flush=True)
        return 0
    finally:
        r.destroy_node(); rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())
