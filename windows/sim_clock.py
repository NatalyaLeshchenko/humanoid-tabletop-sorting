"""Print the simulation time (/clock), print the task JSON with --task, or publish /sim/task/done with --done."""
import sys
import time
import rclpy
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Empty


def main():
    rclpy.init()
    node = rclpy.create_node('pool2_sim_clock')
    try:
        if '--done' in sys.argv:
            publisher = node.create_publisher(Empty, '/sim/task/done', 10)
            deadline = time.monotonic() + 5
            while publisher.get_subscription_count() == 0 and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.1)
            for _ in range(3):
                publisher.publish(Empty())
                rclpy.spin_once(node, timeout_sec=.2)
            print('published /sim/task/done', flush=True)
            return
        if '--task' in sys.argv:
            from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
            from std_msgs.msg import String
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
            got = []
            node.create_subscription(String, '/sim/task', lambda m: got.append(m.data), qos)
            deadline = time.monotonic() + 30
            while not got and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.2)
            if not got:
                raise SystemExit('no /sim/task')
            import json
            print(json.dumps(json.loads(got[-1])), flush=True)  # ASCII: container locale may not be UTF-8
            return
        now = []
        node.create_subscription(Clock, '/clock', lambda m: now.append(m.clock.sec + m.clock.nanosec * 1e-9), 10)
        deadline = time.monotonic() + 10
        while not now and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.1)
        if not now:
            raise SystemExit('no /clock')
        print(f'{now[-1]:.2f}', flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
