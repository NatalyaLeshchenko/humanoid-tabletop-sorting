"""Conservative point-envelope clearance against observed neighbour volumes."""
import numpy as np
from scipy.spatial import ConvexHull


def object_clearance(points, other, normal, margin=.012):
    normal=np.asarray(normal)
    center=np.asarray(other['approximate_body_center_pelvis_m'])
    yaw=np.deg2rad(other.get('yaw_deg_mod_180') or 0.)
    x=np.array([np.cos(yaw),np.sin(yaw),0.]);x-=normal*(x@normal);x/=np.linalg.norm(x)
    y=np.cross(normal,x)
    small,large=sorted(other['visible_footprint_dimensions_m'])
    if other.get('yaw_deg_mod_180') is None:small=large
    local=(np.asarray(points)-center)@np.column_stack((x,y,normal))
    excess=abs(local)-np.array([large,small,other['height_above_observed_table_m']])/2
    signed=np.linalg.norm(np.maximum(excess,0),axis=1)+np.minimum(excess.max(axis=1),0)
    return float(signed.min()-margin)


def upright_target_clearance(points, support, normal, height, radius):
    """Radial clearance of hand points from the target modelled as an upright cylinder.

    Negative means the open hand passes through the object itself during the approach,
    which pushes it away before the fingers close (seen in a real Wilton attempt).
    """
    normal=np.asarray(normal)
    rel=np.asarray(points)-np.asarray(support)
    along=rel@normal
    radial=np.linalg.norm(rel-np.outer(along,normal),axis=1)
    band=(along>-.005)&(along<height+.01)
    return float((radial[band]-radius).min()) if band.any() else 1.


def arm_points(kinematics, side, joints):
    """Sample points along the upper arm, forearm and wrist (link origins, URDF chain)."""
    s='l' if side=='left' else 'r'
    p=[kinematics.transform(name,joints)[:3,3] for name in
       (f'shoulder_yaw_{s}_link',f'elbow_pitch_{s}_link',f'wrist_pitch_{s}_link',f'wrist_roll_{s}_link',
        ('L' if side=='left' else 'R')+'_base_link')]
    upper=np.linspace(p[0],p[1],4);forearm=np.linspace(p[1],p[2],6);wrist=np.linspace(p[3],p[4],3)
    return upper,forearm,wrist


_HAND_CACHE={}


def hand_points_world(kinematics, side, joints, hulls, stride=40):
    """Subsampled collision-hull points of one hand in the pelvis frame."""
    key=(id(hulls),side,stride)
    if key not in _HAND_CACHE:
        _HAND_CACHE[key]=[(body,np.asarray(corners)[::stride]) for body,corners in hulls.items() if '/hand'+side in body]
    points=[]
    for body,corners in _HAND_CACHE[key]:
        t=kinematics.actual_transform(body,joints)
        points.append(corners@t[:3,:3].T+t[:3,3])
    return np.concatenate(points) if points else np.zeros((0,3))


def arm_sweep_clearance(kinematics, side, base_joints, joint_names, waypoints, objects, target_name, normal,
                        hand_command=None, hulls=None, arm_radius=.035, hand_margin=.01, step=.08):
    """Clearance of the moving arm and open hand from observed object boxes along a joint-space path.

    The executor moves between waypoints by joint interpolation, so checking only the straight
    Cartesian hand approach misses sweeps across the table during the high approach (seen: a
    standing tube was knocked over while the left arm crossed to an object on the right).
    The target itself is checked against the upper arm and forearm only; the hand and wrist
    next to it have their own checks. Returns (clearance_m, object_name, part); negative = contact.
    """
    from hand_geometry import commanded_joints
    near,wrist,hand=[],[],[]
    for start,end in zip(waypoints[:-1],waypoints[1:]):
        count=max(2,int(np.ceil(np.max(np.abs(np.asarray(end)-np.asarray(start)))/step))+1)
        for q in np.linspace(start,end,count):
            joints=dict(base_joints);joints.update(zip(joint_names,q))
            if hand_command is not None:joints=commanded_joints(side,hand_command,joints)
            upper,forearm,w=arm_points(kinematics,side,joints)
            near.append(np.concatenate((upper,forearm)));wrist.append(w)
            if hulls is not None:hand.append(hand_points_world(kinematics,side,joints,hulls))
    near=np.concatenate(near);arm=np.concatenate((near,np.concatenate(wrist)))
    hand=np.concatenate(hand) if hand else None
    worst=(1.,None,None)
    for other in objects:
        checks=[(near if other['name']==target_name else arm,arm_radius,'arm')]
        if other['name']!=target_name and hand is not None:checks.append((hand,hand_margin,'hand'))
        for points,margin,part in checks:
            value=object_clearance(points,other,normal,margin=margin)
            if value<worst[0]:worst=(value,other['name'],part)
    return worst


def approach_envelope(local_points, rotation, above, beside, positioned, step=.012):
    poses=[]
    for start,end in ((above,beside),(beside,positioned)):
        count=max(2,int(np.ceil(np.linalg.norm(end-start)/step))+1)
        poses.extend(np.linspace(start,end,count))
    oriented=np.asarray(local_points)@np.asarray(rotation).T
    return np.concatenate([oriented+pose for pose in poses])


def open_hand_hits_surface(hulls, rotation, above, beside, positioned, surface):
    """Check the observed target itself before closing, including other strands."""
    surface=np.asarray(surface)
    if not len(surface):return False
    poses=[]
    for start,end in ((above,beside),(beside,positioned)):
        poses.extend(np.linspace(start,end,max(2,int(np.ceil(np.linalg.norm(end-start)/.006))+1)))
    for points in hulls.values():
        points=np.asarray(points);low=points.min(0);high=points.max(0)
        equations=ConvexHull(points).equations
        for pose in poses:
            local=(surface-pose)@rotation
            near=np.all((local>low)&(local<high),axis=1)
            if not near.any():continue
            signed=(local[near]@equations[:,:3].T+equations[:,3]).max(axis=1)
            if np.any(signed<-.001):return True
    return False
