# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serialize actual MuJoCo collision shapes for the Panda planning world."""
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=2048)
def _mesh_hull(model, mesh_id):
    from scipy.spatial import ConvexHull
    start, count = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
    vertices = np.asarray(model.mesh_vert[start:start+count], dtype=np.float64).copy()
    # MuJoCo's ordinary mesh contacts use the convex hull, not the visual surface.
    hull = ConvexHull(vertices)
    faces = hull.simplices.copy()
    normals = np.cross(vertices[faces[:,1]]-vertices[faces[:,0]], vertices[faces[:,2]]-vertices[faces[:,0]])
    flip = np.einsum('ij,ij->i', normals, hull.equations[:,:3]) < 0
    faces[flip] = faces[flip][:,[0,2,1]]
    return vertices, faces


@lru_cache(maxsize=128)
def _cylinder(radius, half_height):
    import trimesh
    # Keep radial tessellation error below a micrometre for this scene; never
    # substitute a bounding box for the curved collision surface.
    mesh = trimesh.creation.cylinder(radius=radius, height=2*half_height, sections=2048)
    return np.asarray(mesh.vertices), np.asarray(mesh.faces)


def extract_collision_geoms(sim, base_pos, base_quat_xyzw, exclude_body_prefixes=("robot0", "gripper", "mobilebase"), max_dist=1.2, min_size=0.0):
    import mujoco as mj
    from scipy.spatial.transform import Rotation
    model, data = sim.model._model, sim.data._data
    names, positions, rotations, dims, types, sizes = [], [], [], [], [], []
    meshes = {}
    for i in range(model.ngeom):
        if not (model.geom_contype[i] or model.geom_conaffinity[i]):
            continue
        body_name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, model.geom_bodyid[i]) or ''
        if any(body_name.startswith(prefix) for prefix in exclude_body_prefixes):
            continue
        kind, size = int(model.geom_type[i]), model.geom_size[i].copy()
        name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, i) or f'geom_{i}'
        if kind == 6:
            bounds_center, half = np.zeros(3), size
            geometry = None
        elif kind == 5:
            bounds_center, half = np.zeros(3), np.array([size[0], size[0], size[1]])
            geometry = _cylinder(float(size[0]), float(size[1]))
        elif kind == 7:
            geometry = _mesh_hull(model, int(model.geom_dataid[i]))
            lo, hi = geometry[0].min(axis=0), geometry[0].max(axis=0)
            bounds_center, half = (lo+hi)/2, (hi-lo)/2
        else:
            raise ValueError(f'Unsupported physical MuJoCo collision shape {kind}: {name}')
        rotation = data.geom_xmat[i].reshape(3,3).copy()
        center = data.geom_xpos[i]+rotation@bounds_center
        world_half = np.abs(rotation)@half
        delta = np.maximum(np.abs(center[:2]-np.asarray(base_pos)[:2])-world_half[:2], 0)
        if np.linalg.norm(delta)>max_dist or np.max(half*2)<min_size:
            continue
        names.append(name); positions.append(data.geom_xpos[i].copy()); rotations.append(rotation)
        dims.append(half*2); types.append(kind); sizes.append(size)
        if geometry is not None:
            meshes[name] = {'vertices': geometry[0], 'faces': geometry[1]}
    n = len(names)
    payload = dict(base_pos=np.asarray(base_pos), base_quat_xyzw=np.asarray(base_quat_xyzw), names=names,
                   positions=np.asarray(positions).reshape(n,3), rot_mats=np.asarray(rotations).reshape(n,3,3),
                   dims_array=np.asarray(dims).reshape(n,3), geom_types=np.asarray(types,dtype=np.int32),
                   sizes=np.asarray(sizes).reshape(n,3), mesh_data=meshes, n_geoms=n)
    # Frame calibration is measured, not a hardcoded wrist-axis assumption.
    joints = [mj.mj_name2id(model,mj.mjtObj.mjOBJ_JOINT,f'robot0_joint{j}') for j in range(1,8)]
    sites = [i for i in range(model.nsite) if (mj.mj_id2name(model,mj.mjtObj.mjOBJ_SITE,i) or '').endswith('right_grip_site')]
    if all(j>=0 for j in joints) and len(sites)==1:
        site=sites[0]
        payload['eef_calibration'] = dict(joint_pos=data.qpos[model.jnt_qposadr[joints]].copy(),
                                         position=data.site_xpos[site].copy(),
                                         quaternion_xyzw=Rotation.from_matrix(data.site_xmat[site].reshape(3,3)).as_quat())
    return payload
