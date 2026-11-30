# Humanoid Tabletop Sorting · Team 012

Team 012's hackathon submission sorts tabletop objects into trays with a Tiangong Pro humanoid in the competition simulator. The robot reads the category-to-tray mapping from `/sim/task` and uses head and torso RGB-D cameras, camera calibration data and ROS TF, joint encoders, hand feedback, and wrist force sensors to pick up and place objects.

**Natalia Leshchenko** developed the collision-aware grasp planner and delivery to the assigned trays. She implemented grasp retention checks using finger position and effort feedback, integrated the automatic sorting loop, and packaged the ROS 2 submission for the competition runner.

## Run the solution

Use the competition simulator image with ROS 2 Humble, system Python 3.10, and the built workspace overlay in `/solution/install/setup.bash`.

If the dependencies have not been provisioned, run `bash setup.sh` once inside the container. The script installs NumPy 1.26.4, SciPy, CPU PyTorch, and Ultralytics into the image's system Python and configures the bundled detector weights. [Setup script](setup.sh) · [Model weights](vision/models/best.pt)

```bash
cd /solution
source install/setup.bash
bash run.sh
```

The submission entry point starts the fast sorting loop. It uses a budget of 270 simulation seconds for `sort2` and 405 for `sort3`, reserving at least 70 seconds before starting another item. The run ends by publishing `/sim/task/done`. [Entry point](run.sh) · [Fast loop](scripts/run_fast.sh)

## Supported tasks

| Task | Behavior |
| --- | --- |
| Pool 2, `sort2` | Prioritizes Wilton, Beta Glucan, and Marc Anthony containers for side grasps. It attempts the harder Deskstar box and cable if time remains. |
| Pool 2, `sort3` | Runs the same pipeline for classes recognized by the detector and mapped to supported trays. |
| Pool 6, test tubes | Outside the supported object set. |

In the team's reported `sort2` trials with randomized layouts, the robot placed one or two items in their assigned trays. Some tightly packed layouts yielded zero placements. The team recorded zero dropped objects in those trials.

## Perception and manipulation pipeline

1. **Observe the table.** Capture RGB-D frames from the head and torso cameras at three head viewpoints. [Scene capture](windows/observe_pool2.py)
2. **Segment objects.** Run YOLO11n-seg on the RGB images to obtain instance masks. The team trained the detector on 12 layouts using manually supplied box prompts and SAM 2.1 masks. [Inference](vision/predict_pool2.py)
3. **Estimate object geometry.** Back-project the masked depth pixels with camera intrinsics and transform the points into the robot's pelvis frame using timestamped ROS TF. Fit the tabletop plane and estimate object center, height, footprint, and yaw when it is observable. [RGB-D geometry](vision/rgbd_geometry.py) · [Object localization](vision/localize_pool2.py)
4. **Check consistency across views.** Fuse center estimates with a median and check their spread across observations. The consistency check uses a 2 cm threshold with at least two clean observations or 1 cm with at least three observations. It also accepts one clean observation when it is the only sighting. [Localization fusion](vision/fuse_localization.py)
5. **Plan a grasp.** Prioritize nearby objects suited to side grasps. Try grasp templates first, then search a wider set of hand poses using the robot’s kinematics and hand collision meshes. Check candidate approaches against the tabletop, nearby objects, and tray walls. Reconsider blocked objects after a successful delivery clears space. [Object selection](vision/select_next.py) · [Grasp planning](windows/plan_pool2_grasp.py)
6. **Pick up and verify.** Approach from above and from the side, close the hand, and lift the object by about 6 cm for a typical side grasp. Use thumb effort, finger closure, and finger effort to check that the object is held. [Grasp execution](windows/fast_grasp.py) · [Grasp feedback](vision/hand_holding.py)
7. **Deliver to the assigned tray.** Locate the tray by color and depth, choose a free placement position, and check the lift, transfer, and lowering path for collisions. Monitor wrist force and finger effort during transfer. [Tray localization](vision/localize_tray.py) · [Delivery planning](windows/deliver_pool2.py) · [Delivery execution](windows/fast_deliver.py)

Objects in tightly packed layouts, near tray walls, or occluded by the tall Deskstar box can be skipped when the robot lacks a reliable observation or a collision-free grasp.

## Staged run for debugging

The staged pipeline runs each step separately, checks camera observations between steps, and searches a wider set of grasp poses. Run it in the simulator container with an extended time budget. [Staged runner](scripts/run_all.sh)

```bash
NSSR_SOLUTION=1 BUDGET=3000 PLAN_TIMEOUT=600 bash scripts/run_all.sh
```
