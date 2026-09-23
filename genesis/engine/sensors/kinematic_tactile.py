import dataclasses
from collections.abc import Iterator
from typing import TYPE_CHECKING, ClassVar, NamedTuple

import numpy as np
import torch

import quadrants as qd

import genesis as gs
import genesis.utils.array_class as array_class
import genesis.utils.geom as gu
import genesis.utils.sdf as sdf
from genesis.engine.bvh import STACK_SIZE as _BVH_STACK_SIZE
from genesis.engine.solvers.rigid.collider.utils import func_point_in_geom_aabb
from genesis.options.sensors import ContactDepthProbe as ContactDepthProbeOptions
from genesis.options.sensors import ContactProbe as ContactProbeOptions
from genesis.options.sensors import KinematicTaxel as KinematicTaxelOptions
from genesis.utils.array_class import V, DataItem, DataKind
from genesis.utils.misc import qd_to_torch
from genesis.utils.raycast_qd import closest_point_on_triangle, get_triangle_vertices, triangle_face_normal

from .base_sensor import LinkAttachedSensorMixin, RigidSensorArrayMixin, SimpleSensor, SimpleSensorArray
from .contact_force import ContactFilterArrayMixin, _func_link_is_filtered
from .probe import ProbeSensorArrayMixin, ProbeSensorMixin, func_noised_probe_radius
from .tactile_shared import (
    ContactDepthQueryArrayMixin,
    ContactPrefilterArrayMixin,
    ContactPrefilterState,
    SpatialCrosstalkArrayMixin,
    ViscoelasticHysteresisArrayMixin,
    func_sphere_intersects_aabb,
)

if TYPE_CHECKING:
    from genesis.utils.ring_buffer import TensorRingBuffer
    from genesis.vis.rasterizer_context import RasterizerContext


@dataclasses.dataclass(eq=True, kw_only=False, frozen=True)
class KinematicTaxelInfo:
    """The spring-damper parameters of each kinematic taxel sensor: normal stiffness, damping and exponent, shear and
    twist scalars."""

    kind: ClassVar[DataKind] = DataKind.CONSTANT

    normal_stiffness: qd.Tensor
    normal_damping: qd.Tensor
    normal_exponent: qd.Tensor
    shear_scalar: qd.Tensor
    twist_scalar: qd.Tensor


def get_kinematic_taxel_info(n_sensors):
    return KinematicTaxelInfo(
        normal_stiffness=V(dtype=gs.qd_float, shape=(n_sensors,)),
        normal_damping=V(dtype=gs.qd_float, shape=(n_sensors,)),
        normal_exponent=V(dtype=gs.qd_float, shape=(n_sensors,)),
        shear_scalar=V(dtype=gs.qd_float, shape=(n_sensors,)),
        twist_scalar=V(dtype=gs.qd_float, shape=(n_sensors,)),
    )


@qd.func
def _func_query_contact_depth_penetration(
    i_b: int,
    i_s: int,
    probe_pos: qd.types.vector(3),
    probe_radius_gt: float,
    probe_radius_m: float,
    dyn_state: array_class.DynState,
    prefilter_state: ContactPrefilterState,
    dyn_info: array_class.DynInfo,
    collider_info: array_class.ColliderInfo,
):
    """
    Return the largest probe penetration over the distinct opposing geoms of the sensor link from their signed distance
    fields (SDFs), for both probe radii.
    """
    max_pen_gt = gs.qd_float(0.0)
    max_pen_m = gs.qd_float(0.0)

    n_g = prefilter_state.sensor_n_geoms[i_b, i_s]
    for i_g_ in range(n_g):
        i_g = prefilter_state.sensor_geoms_idx[i_b, i_s, i_g_]
        g_pos = dyn_state.geoms.pos[i_g, i_b]
        g_quat = dyn_state.geoms.quat[i_g, i_b]
        sd = sdf.sdf_func_world_local(i_g, probe_pos, g_pos, g_quat, dyn_info.geoms, collider_info.sdf)
        pen_gt = probe_radius_gt - sd
        if pen_gt > max_pen_gt:
            max_pen_gt = pen_gt
        pen_m = probe_radius_m - sd
        if pen_m > max_pen_m:
            max_pen_m = pen_m

    return max_pen_gt, max_pen_m


@qd.kernel
def _kernel_build_sensor_contact_idx(
    filter_links_idx: qd.types.ndarray(),
    collider_state: array_class.ColliderState,
    prefilter_state: ContactPrefilterState,
    links_info: array_class.SensorsLinksInfo,
):
    """
    Build the compact contact index of each (environment, sensor) pair for the KinematicTaxel pre-pass.

    The kernel parallelizes over ``(n_batches, n_sensors)``, and the per-probe contact scan of the main kernel drops
    from O(n_probes * n_contacts) to O(n_probes * sensor_n_contacts). The counterpart filter applies here, before the
    per-sensor cap: a contact tied to the sensor link only through a filtered counterpart is dropped and consumes no cap
    slot, so a large filtered manifold such as the ground cannot starve an allowed contact. An overflow of the cap (a
    count reaching the last dimension of ``sensor_contacts_idx``) truncates the list silently (see the
    ``MAX_CONTACTS_PER_SENSOR`` comment in tactile_shared.py).
    """
    n_sensors = links_info.links_idx.shape[0]
    n_batches = prefilter_state.sensor_n_contacts.shape[0]
    max_per_sensor = prefilter_state.sensor_contacts_idx.shape[2]
    for i_b, i_s in qd.ndrange(n_batches, n_sensors):
        link = links_info.links_idx[i_s]
        count = gs.qd_int(0)
        n_c = collider_state.n_contacts[i_b]
        for i_c in range(n_c):
            if count >= max_per_sensor:
                break
            link_a = collider_state.contact_data.link_a[i_c, i_b]
            link_b = collider_state.contact_data.link_b[i_c, i_b]
            is_on_a = link_a == link and not _func_link_is_filtered(i_s, link_b, filter_links_idx)
            is_on_b = link_b == link and not _func_link_is_filtered(i_s, link_a, filter_links_idx)
            if is_on_a or is_on_b:
                prefilter_state.sensor_contacts_idx[i_b, i_s, count] = i_c
                count = count + 1
        prefilter_state.sensor_n_contacts[i_b, i_s] = count


@qd.kernel
def _kernel_build_sensor_geom_idx(
    filter_links_idx: qd.types.ndarray(),
    collider_state: array_class.ColliderState,
    prefilter_state: ContactPrefilterState,
    links_info: array_class.SensorsLinksInfo,
):
    """
    Build the compact, deduplicated list of the opposing contacting geoms of each (environment, sensor) pair for the
    signed distance field (SDF) query path.

    The kernel parallelizes over ``(n_batches, n_sensors)`` and records the opposing geom of each contact, the side away
    from the sensor link. Deduplication collapses the fan-out of a multicontact (tens of contacts on one pressing object
    give one geom), so the per-probe loop of the SDF path runs once per distinct contacting geom. A contact whose
    counterpart link is in the ``filter_links_idx`` row of sensor ``i_s`` is skipped, so the SDF query loop never sees a
    filtered geom (the raycast path filters the same way in ``_kernel_build_sensor_candidate_geom_mask``) and the filter
    stays out of the per-probe loops. An overflow of the cap (a count reaching the last dimension of
    ``sensor_geoms_idx``) truncates the list silently (see the ``MAX_GEOMS_PER_SENSOR`` comment in tactile_shared.py).
    """
    n_sensors = links_info.links_idx.shape[0]
    n_batches = prefilter_state.sensor_n_geoms.shape[0]
    max_per_sensor = prefilter_state.sensor_geoms_idx.shape[2]
    for i_b, i_s in qd.ndrange(n_batches, n_sensors):
        link = links_info.links_idx[i_s]
        count = gs.qd_int(0)
        n_c = collider_state.n_contacts[i_b]
        for i_c in range(n_c):
            link_a = collider_state.contact_data.link_a[i_c, i_b]
            link_b = collider_state.contact_data.link_b[i_c, i_b]
            # A self-contact (sensor link on both sides) is deduped naturally below.
            for side in qd.static(range(2)):
                c_link = link_a if side == 0 else link_b
                counterpart_link = link_b if side == 0 else link_a
                if c_link == link and not _func_link_is_filtered(i_s, counterpart_link, filter_links_idx):
                    i_g = (
                        collider_state.contact_data.geom_b[i_c, i_b]
                        if side == 0
                        else collider_state.contact_data.geom_a[i_c, i_b]
                    )
                    already = False
                    for i_seen in range(count):
                        if prefilter_state.sensor_geoms_idx[i_b, i_s, i_seen] == i_g:
                            already = True
                    if not already and count < max_per_sensor:
                        prefilter_state.sensor_geoms_idx[i_b, i_s, count] = i_g
                        count = count + 1
        prefilter_state.sensor_n_geoms[i_b, i_s] = count


@qd.func
def _func_query_contact_depth(
    i_b: int,
    i_s: int,
    probe_pos: qd.types.vector(3),
    probe_radius_gt: float,
    probe_radius_m: float,
    dyn_state: array_class.DynState,
    prefilter_state: ContactPrefilterState,
    dyn_info: array_class.DynInfo,
    rigid_info: array_class.RigidInfo,
    collider_info: array_class.ColliderInfo,
    collider_static_config: qd.template(),
    eps: float,
):
    """
    Query the contact of one probe at two radii in one signed distance field (SDF) and normal pass, for the ground truth
    (GT) radius and the noised radius.

    The func iterates over the deduplicated list of opposing geoms of the (env, sensor) pair that
    ``_kernel_build_sensor_geom_idx`` built. Every geom in that list contacts the tracked link of the sensor, so the
    reported contact link is ``geoms_info.link_idx[i_g]``, the link owning the opposing geom. The axis-aligned bounding
    box (AABB) prefilter expands by ``max(probe_radius_gt, probe_radius_m)`` and covers both radii. A caller without a
    noised radius passes ``probe_radius_m == probe_radius_gt``.
    """
    max_pen_gt = gs.qd_float(0.0)
    contact_link_gt = gs.qd_int(-1)
    contact_normal_gt = qd.Vector.zero(gs.qd_float, 3)
    max_pen_m = gs.qd_float(0.0)
    contact_link_m = gs.qd_int(-1)
    contact_normal_m = qd.Vector.zero(gs.qd_float, 3)

    aabb_expansion = qd.max(probe_radius_gt, probe_radius_m)
    n_g = prefilter_state.sensor_n_geoms[i_b, i_s]
    for i_g_ in range(n_g):
        i_g = prefilter_state.sensor_geoms_idx[i_b, i_s, i_g_]
        if func_point_in_geom_aabb(i_g, i_b, probe_pos, aabb_expansion, dyn_state):
            g_pos = dyn_state.geoms.pos[i_g, i_b]
            g_quat = dyn_state.geoms.quat[i_g, i_b]
            sd = sdf.sdf_func_world_local(i_g, probe_pos, g_pos, g_quat, dyn_info.geoms, collider_info.sdf)
            pen_gt = probe_radius_gt - sd
            pen_m = probe_radius_m - sd
            # Compute the SDF normal at most once across both branches.
            need_normal = (pen_gt > max_pen_gt and pen_gt > eps) or (pen_m > max_pen_m and pen_m > eps)
            if need_normal:
                normal = sdf.sdf_func_normal_world_local(
                    i_g, probe_pos, g_pos, g_quat, dyn_info.geoms, rigid_info, collider_info.sdf, collider_static_config
                )
                contact_link = dyn_info.geoms.link_idx[i_g]
                if pen_gt > max_pen_gt and pen_gt > eps:
                    max_pen_gt = pen_gt
                    contact_link_gt = contact_link
                    contact_normal_gt = normal
                if pen_m > max_pen_m and pen_m > eps:
                    max_pen_m = pen_m
                    contact_link_m = contact_link
                    contact_normal_m = normal

    return max_pen_gt, contact_link_gt, contact_normal_gt, max_pen_m, contact_link_m, contact_normal_m


@qd.func
def _func_kinematic_spring_damper(
    i_b: int,
    sensor_link_idx: int,
    max_penetration: float,
    contact_link: int,
    contact_normal: qd.types.vector(3),
    probe_pos: qd.types.vector(3),
    probe_pos_local: qd.types.vector(3),
    link_quat: qd.types.vector(4),
    normal_stiffness: float,
    normal_damping: float,
    normal_exponent: float,
    shear_scalar: float,
    twist_scalar: float,
    dyn_state: array_class.DynState,
):
    """
    Return the spring-damper force and torque in the sensor link frame from the contact query of one probe.

    The ground truth (GT) and measured branches of ``_kernel_kinematic_taxel`` share it and differ only in the
    dual-radius query result they feed in. It returns ``(force_local, torque_local)``, both zero when ``max_penetration
    <= 0``.
    """
    force_local = qd.Vector.zero(gs.qd_float, 3)
    torque_local = qd.Vector.zero(gs.qd_float, 3)
    if max_penetration > 0:
        contact_normal_local = gu.qd_inv_transform_by_quat(contact_normal, link_quat)
        s = qd.pow(max_penetration, normal_exponent)
        force_local = contact_normal_local * (normal_stiffness * s)

        if contact_link >= 0:
            contact_vel = dyn_state.links.cd_vel[contact_link, i_b] + dyn_state.links.cd_ang[contact_link, i_b].cross(
                probe_pos - dyn_state.links.root_COM[contact_link, i_b]
            )
            sensor_vel = dyn_state.links.cd_vel[sensor_link_idx, i_b] + dyn_state.links.cd_ang[
                sensor_link_idx, i_b
            ].cross(probe_pos - dyn_state.links.root_COM[sensor_link_idx, i_b])
            rel_vel_world = contact_vel - sensor_vel
            rel_vel_local = gu.qd_inv_transform_by_quat(rel_vel_world, link_quat)

            vn_dot = rel_vel_local.dot(contact_normal_local)
            v_t_local = rel_vel_local - contact_normal_local * vn_dot
            force_local += contact_normal_local * (normal_damping * s * vn_dot) - shear_scalar * v_t_local

            rel_ang_world = dyn_state.links.cd_ang[contact_link, i_b] - dyn_state.links.cd_ang[sensor_link_idx, i_b]
            omega_n = rel_ang_world.dot(contact_normal)
            torque_local = probe_pos_local.cross(force_local) - contact_normal_local * (twist_scalar * omega_n)
        else:
            torque_local = probe_pos_local.cross(force_local)

    return force_local, torque_local


@qd.kernel
def _kernel_kinematic_taxel(
    i_slot: int,
    measured_equals_gt: int,
    probe_sensor_idx: qd.types.ndarray(),
    sensor_probe_start: qd.types.ndarray(),
    n_probes_per_sensor: qd.types.ndarray(),
    probe_positions_local: qd.types.ndarray(),
    probe_radii: qd.types.ndarray(),
    probe_radii_noise: qd.types.ndarray(),
    probe_gains: qd.types.ndarray(),
    ground_truth_timeline: qd.Tensor,
    measured_timeline: qd.Tensor,
    dyn_state: array_class.DynState,
    prefilter_state: ContactPrefilterState,
    dyn_info: array_class.DynInfo,
    rigid_info: array_class.RigidInfo,
    collider_info: array_class.ColliderInfo,
    links_info: array_class.SensorsLinksInfo,
    sensors_cache_start: qd.Tensor,
    taxel_info: KinematicTaxelInfo,
    collider_static_config: qd.template(),
    eps: float,
):
    total_n_probes = probe_positions_local.shape[0]
    n_batches = ground_truth_timeline.shape[1]

    for i_p, i_b in qd.ndrange(total_n_probes, n_batches):
        i_s = probe_sensor_idx[i_p]
        probe_idx_in_sensor = i_p - sensor_probe_start[i_s]
        cache_start = sensors_cache_start[i_s]
        n_probes = n_probes_per_sensor[i_s]
        force_start = cache_start + probe_idx_in_sensor * 3
        torque_start = cache_start + n_probes * 3 + probe_idx_in_sensor * 3

        # Inactive filler probe (probe_radius == 0): reads zero force/torque, no contact query.
        if probe_radii[i_p] <= gs.qd_float(0.0):
            for j in qd.static(range(3)):
                ground_truth_timeline[i_slot, i_b, force_start + j] = gs.qd_float(0.0)
                ground_truth_timeline[i_slot, i_b, torque_start + j] = gs.qd_float(0.0)
                measured_timeline[i_slot, i_b, force_start + j] = gs.qd_float(0.0)
                measured_timeline[i_slot, i_b, torque_start + j] = gs.qd_float(0.0)
            continue

        probe_pos_local = qd.Vector(
            [probe_positions_local[i_p, 0], probe_positions_local[i_p, 1], probe_positions_local[i_p, 2]]
        )

        sensor_link_idx = links_info.links_idx[i_s]
        link_pos = dyn_state.links.pos[sensor_link_idx, i_b]
        link_quat = dyn_state.links.quat[sensor_link_idx, i_b]

        probe_pos = link_pos + gu.qd_transform_by_quat(probe_pos_local, link_quat)

        probe_radius = probe_radii[i_p]
        probe_radius_noise = probe_radii_noise[i_p]
        use_noised_radius = probe_radius_noise > eps
        probe_radius_m = (
            func_noised_probe_radius(probe_radius, probe_radius_noise) if use_noised_radius else probe_radius
        )

        (
            max_penetration_gt,
            contact_link_gt,
            contact_normal_gt,
            max_penetration_m,
            contact_link_m,
            contact_normal_m,
        ) = _func_query_contact_depth(
            i_b,
            i_s,
            probe_pos,
            probe_radius,
            probe_radius_m,
            dyn_state,
            prefilter_state,
            dyn_info,
            rigid_info,
            collider_info,
            collider_static_config,
            eps,
        )

        force_local_gt, torque_local_gt = _func_kinematic_spring_damper(
            i_b,
            sensor_link_idx,
            max_penetration_gt,
            contact_link_gt,
            contact_normal_gt,
            probe_pos,
            probe_pos_local,
            link_quat,
            taxel_info.normal_stiffness[i_s],
            taxel_info.normal_damping[i_s],
            taxel_info.normal_exponent[i_s],
            taxel_info.shear_scalar[i_s],
            taxel_info.twist_scalar[i_s],
            dyn_state,
        )

        force_local_m = force_local_gt
        torque_local_m = torque_local_gt
        if measured_equals_gt == 0:
            # The measured branch differs from GT: either some probe has a noised sensing radius or a non-unit
            # per-(env, probe) gain. Gain scales the measured penetration only; force / torque then scale as
            # ``gain ** normal_exponent`` since they derive from ``s = max_penetration_m ** normal_exponent``.
            max_penetration_m = max_penetration_m * probe_gains[i_b, i_p]
            force_local_m, torque_local_m = _func_kinematic_spring_damper(
                i_b,
                sensor_link_idx,
                max_penetration_m,
                contact_link_m,
                contact_normal_m,
                probe_pos,
                probe_pos_local,
                link_quat,
                taxel_info.normal_stiffness[i_s],
                taxel_info.normal_damping[i_s],
                taxel_info.normal_exponent[i_s],
                taxel_info.shear_scalar[i_s],
                taxel_info.twist_scalar[i_s],
                dyn_state,
            )

        for j in qd.static(range(3)):
            ground_truth_timeline[i_slot, i_b, force_start + j] = force_local_gt[j]
            ground_truth_timeline[i_slot, i_b, torque_start + j] = torque_local_gt[j]
            measured_timeline[i_slot, i_b, force_start + j] = force_local_m[j]
            measured_timeline[i_slot, i_b, torque_start + j] = torque_local_m[j]


@qd.kernel
def _kernel_contact_depth_probe(
    i_slot: int,
    probe_sensor_idx: qd.types.ndarray(),
    sensor_probe_start: qd.types.ndarray(),
    probe_positions_local: qd.types.ndarray(),
    probe_radii: qd.types.ndarray(),
    probe_radii_noise: qd.types.ndarray(),
    probe_gains: qd.types.ndarray(),
    ground_truth_timeline: qd.Tensor,
    measured_timeline: qd.Tensor,
    dyn_state: array_class.DynState,
    prefilter_state: ContactPrefilterState,
    dyn_info: array_class.DynInfo,
    collider_info: array_class.ColliderInfo,
    links_info: array_class.SensorsLinksInfo,
    sensors_cache_start: qd.Tensor,
):
    total_n_probes = probe_positions_local.shape[0]
    n_batches = ground_truth_timeline.shape[1]

    for i_p, i_b in qd.ndrange(total_n_probes, n_batches):
        i_s = probe_sensor_idx[i_p]
        cache_idx = sensors_cache_start[i_s] + i_p - sensor_probe_start[i_s]

        # Inactive filler probe (probe_radius == 0): reads zero depth (which contact-probe interprets as no contact).
        if probe_radii[i_p] <= gs.qd_float(0.0):
            ground_truth_timeline[i_slot, i_b, cache_idx] = gs.qd_float(0.0)
            measured_timeline[i_slot, i_b, cache_idx] = gs.qd_float(0.0)
            continue

        probe_pos_local = qd.Vector(
            [probe_positions_local[i_p, 0], probe_positions_local[i_p, 1], probe_positions_local[i_p, 2]]
        )

        sensor_link_idx = links_info.links_idx[i_s]
        link_pos = dyn_state.links.pos[sensor_link_idx, i_b]
        link_quat = dyn_state.links.quat[sensor_link_idx, i_b]

        probe_pos = link_pos + gu.qd_transform_by_quat(probe_pos_local, link_quat)

        probe_radius = probe_radii[i_p]
        probe_radius_noise = probe_radii_noise[i_p]
        probe_radius_m = (
            func_noised_probe_radius(probe_radius, probe_radius_noise) if probe_radius_noise > gs.EPS else probe_radius
        )

        max_penetration_gt, max_penetration_m = _func_query_contact_depth_penetration(
            i_b, i_s, probe_pos, probe_radius, probe_radius_m, dyn_state, prefilter_state, dyn_info, collider_info
        )
        # The gain applies to the measured branch only
        max_penetration_m = max_penetration_m * probe_gains[i_b, i_p]
        ground_truth_timeline[i_slot, i_b, cache_idx] = max_penetration_gt
        measured_timeline[i_slot, i_b, cache_idx] = max_penetration_m


# ============================ Raycast / BVH contact-depth path ============================


@qd.kernel
def _kernel_build_sensor_candidate_geom_mask(
    sensor_candidate_geom_mask: qd.Tensor,
    collider_state: array_class.ColliderState,
    prefilter_state: ContactPrefilterState,
    links_info: array_class.SensorsLinksInfo,
):
    """
    Scatter the per-(env, sensor) candidate-geom bitmask from the prefiltered contact list.

    It runs only when the array is in ``contact_depth_query="raycast"`` mode. The leaf loop of the bounding volume
    hierarchy (BVH) consults the mask to skip the triangles whose owning geom is outside the current contact list of the
    sensor. Only the geom on the side opposite the sensor link is marked, as in the ``i_g = <other geom>`` selection of
    the SDF path: marking the own geom of the sensor would let the closest-point test of the BVH latch onto its own
    surface and pin the reported depth to ``probe_radius``, whatever the pressing object. The counterpart filter is
    already applied while building ``sensor_contacts_idx``, so every listed contact is an allowed one.
    """
    n_batches = prefilter_state.sensor_n_contacts.shape[0]
    n_sensors = prefilter_state.sensor_n_contacts.shape[1]
    n_geoms = sensor_candidate_geom_mask.shape[2]
    for i_b, i_s in qd.ndrange(n_batches, n_sensors):
        for i_g in range(n_geoms):
            sensor_candidate_geom_mask[i_b, i_s, i_g] = False
        link = links_info.links_idx[i_s]
        n_c = prefilter_state.sensor_n_contacts[i_b, i_s]
        for i_c_ in range(n_c):
            i_c = prefilter_state.sensor_contacts_idx[i_b, i_s, i_c_]
            if collider_state.contact_data.link_a[i_c, i_b] == link:
                sensor_candidate_geom_mask[i_b, i_s, collider_state.contact_data.geom_b[i_c, i_b]] = True
            if collider_state.contact_data.link_b[i_c, i_b] == link:
                sensor_candidate_geom_mask[i_b, i_s, collider_state.contact_data.geom_a[i_c, i_b]] = True


@qd.func
def _func_query_contact_depth_penetration_bvh(
    i_t: int,
    i_b: int,
    i_s: int,
    probe_pos: qd.types.vector(3),
    probe_radius_gt: float,
    probe_radius_m: float,
    bvh_nodes: qd.template(),
    bvh_morton_codes: qd.template(),
    sensor_candidate_geom_mask: qd.template(),
    dyn_state: array_class.DynState,
    dyn_info: array_class.DynInfo,
):
    """
    Return the probe penetration at two radii from the nearest candidate triangle of a bounding volume hierarchy (BVH).

    The signed distance to the nearest candidate triangle takes its sign from the face normal of that triangle, negative
    when the probe is inside the surface, like ``_func_elastomer_min_signed_dist_bvh``. The penetration is ``max(0, R -
    sd)`` per radius, the ``pen = R - sd`` of the SDF path: it keeps growing as the probe penetrates, where an unsigned
    closest-point distance would fold back at ``R``. The return mirrors ``_func_query_contact_depth_penetration`` with
    the signed distance of the nearest triangle appended, so a split-tree caller selects the globally nearest answer
    (see the fold in the kernels).
    """
    # The tree's own leaf count: a compacted-subset tree (see RaycastContext.activate) has fewer leaves than faces.
    n_triangles = bvh_morton_codes.shape[1]
    radius_query = qd.max(probe_radius_gt, probe_radius_m)
    best_dist_sq = radius_query * radius_query
    best_signed = radius_query

    node_stack = qd.Vector.zero(gs.qd_int, qd.static(_BVH_STACK_SIZE))
    node_stack[0] = 0
    stack_idx = 1

    while stack_idx > 0:
        stack_idx -= 1
        node_idx = node_stack[stack_idx]
        node = bvh_nodes[i_t, node_idx]

        if not func_sphere_intersects_aabb(probe_pos, best_dist_sq, node.bound.min, node.bound.max):
            continue

        if node.left == -1:
            sorted_leaf_idx = node_idx - (n_triangles - 1)
            i_f = qd.cast(bvh_morton_codes[i_t, sorted_leaf_idx][1], gs.qd_int)
            i_g = dyn_info.faces.geom_idx[i_f]
            if not sensor_candidate_geom_mask[i_b, i_s, i_g]:
                continue

            tri = get_triangle_vertices(i_f, i_b, dyn_state, dyn_info)
            v0 = tri[:, 0]
            v1 = tri[:, 1]
            v2 = tri[:, 2]

            closest = closest_point_on_triangle(probe_pos, v0, v1, v2)
            diff = probe_pos - closest
            d_sq = diff.dot(diff)
            if d_sq < best_dist_sq:
                d = qd.sqrt(d_sq)
                fn = triangle_face_normal(v0, v1, v2)
                sign_v = qd.select(diff.dot(fn) >= gs.qd_float(0.0), gs.qd_float(1.0), gs.qd_float(-1.0))
                best_signed = d * sign_v
                best_dist_sq = d_sq
        else:
            if stack_idx < qd.static(_BVH_STACK_SIZE - 2):
                node_stack[stack_idx] = node.left
                node_stack[stack_idx + 1] = node.right
                stack_idx += 2

    max_pen_gt = qd.max(gs.qd_float(0.0), probe_radius_gt - best_signed)
    max_pen_m = qd.max(gs.qd_float(0.0), probe_radius_m - best_signed)
    return max_pen_gt, max_pen_m, best_signed


@qd.func
def _func_query_contact_depth_bvh(
    i_t: int,
    i_b: int,
    i_s: int,
    probe_pos: qd.types.vector(3),
    probe_radius_gt: float,
    probe_radius_m: float,
    bvh_nodes: qd.template(),
    bvh_morton_codes: qd.template(),
    sensor_candidate_geom_mask: qd.template(),
    dyn_state: array_class.DynState,
    dyn_info: array_class.DynInfo,
):
    """
    Query the contact of one probe at two radii against a bounding volume hierarchy (BVH), with the contact normal and
    link, in the return layout of ``_func_query_contact_depth``.

    The nearest candidate triangle gives the signed distance, negative when the probe is inside the surface, and ``pen =
    R - sd`` matches the SDF path. The returned contact normal is the outward face normal of the nearest triangle, which
    the spring-damper model uses as the surface normal. The signed distance is appended, so a split-tree caller selects
    the globally nearest answer (see the fold in the kernels).
    """
    # The tree's own leaf count: a compacted-subset tree (see RaycastContext.activate) has fewer leaves than faces.
    n_triangles = bvh_morton_codes.shape[1]
    radius_query = qd.max(probe_radius_gt, probe_radius_m)
    best_dist_sq = radius_query * radius_query
    best_signed = radius_query
    contact_link = gs.qd_int(-1)
    contact_normal = qd.Vector.zero(gs.qd_float, 3)

    node_stack = qd.Vector.zero(gs.qd_int, qd.static(_BVH_STACK_SIZE))
    node_stack[0] = 0
    stack_idx = 1

    while stack_idx > 0:
        stack_idx -= 1
        node_idx = node_stack[stack_idx]
        node = bvh_nodes[i_t, node_idx]

        if not func_sphere_intersects_aabb(probe_pos, best_dist_sq, node.bound.min, node.bound.max):
            continue

        if node.left == -1:
            sorted_leaf_idx = node_idx - (n_triangles - 1)
            i_f = qd.cast(bvh_morton_codes[i_t, sorted_leaf_idx][1], gs.qd_int)
            i_g = dyn_info.faces.geom_idx[i_f]
            if not sensor_candidate_geom_mask[i_b, i_s, i_g]:
                continue

            tri = get_triangle_vertices(i_f, i_b, dyn_state, dyn_info)
            v0 = tri[:, 0]
            v1 = tri[:, 1]
            v2 = tri[:, 2]

            closest = closest_point_on_triangle(probe_pos, v0, v1, v2)
            diff = probe_pos - closest
            d_sq = diff.dot(diff)
            if d_sq < best_dist_sq:
                d = qd.sqrt(d_sq)
                fn = triangle_face_normal(v0, v1, v2)
                sign_v = qd.select(diff.dot(fn) >= gs.qd_float(0.0), gs.qd_float(1.0), gs.qd_float(-1.0))
                best_signed = d * sign_v
                best_dist_sq = d_sq
                contact_link = dyn_info.geoms.link_idx[i_g]
                contact_normal = fn
        else:
            if stack_idx < qd.static(_BVH_STACK_SIZE - 2):
                node_stack[stack_idx] = node.left
                node_stack[stack_idx + 1] = node.right
                stack_idx += 2

    # Penetration only; the link / normal are meaningful only for the branch that actually reports contact.
    max_pen_gt = qd.max(gs.qd_float(0.0), probe_radius_gt - best_signed)
    max_pen_m = qd.max(gs.qd_float(0.0), probe_radius_m - best_signed)
    contact_link_gt = contact_link if max_pen_gt > gs.qd_float(0.0) else gs.qd_int(-1)
    contact_link_m = contact_link if max_pen_m > gs.qd_float(0.0) else gs.qd_int(-1)
    contact_normal_gt = contact_normal if max_pen_gt > gs.qd_float(0.0) else qd.Vector.zero(gs.qd_float, 3)
    contact_normal_m = contact_normal if max_pen_m > gs.qd_float(0.0) else qd.Vector.zero(gs.qd_float, 3)
    return max_pen_gt, contact_link_gt, contact_normal_gt, max_pen_m, contact_link_m, contact_normal_m, best_signed


@qd.kernel(fastcache=False)
def _kernel_contact_depth_probe_bvh(
    i_slot: int,
    probe_sensor_idx: qd.types.ndarray(),
    env_bvh_idx_a: qd.types.ndarray(),
    env_bvh_idx_b: qd.types.ndarray(),
    sensor_probe_start: qd.types.ndarray(),
    probe_positions_local: qd.types.ndarray(),
    probe_radii: qd.types.ndarray(),
    probe_radii_noise: qd.types.ndarray(),
    probe_gains: qd.types.ndarray(),
    sensor_candidate_geom_mask: qd.Tensor,
    bvh_nodes_a: qd.template(),
    bvh_morton_codes_a: qd.template(),
    bvh_nodes_b: qd.template(),
    bvh_morton_codes_b: qd.template(),
    ground_truth_timeline: qd.Tensor,
    measured_timeline: qd.Tensor,
    dyn_state: array_class.DynState,
    dyn_info: array_class.DynInfo,
    links_info: array_class.SensorsLinksInfo,
    sensors_cache_start: qd.Tensor,
    is_split: qd.template(),
):
    total_n_probes = probe_positions_local.shape[0]
    n_batches = ground_truth_timeline.shape[1]

    for i_p, i_b in qd.ndrange(total_n_probes, n_batches):
        i_s = probe_sensor_idx[i_p]
        cache_idx = sensors_cache_start[i_s] + i_p - sensor_probe_start[i_s]

        if probe_radii[i_p] <= gs.qd_float(0.0):
            ground_truth_timeline[i_slot, i_b, cache_idx] = gs.qd_float(0.0)
            measured_timeline[i_slot, i_b, cache_idx] = gs.qd_float(0.0)
            continue

        probe_pos_local = qd.Vector(
            [probe_positions_local[i_p, 0], probe_positions_local[i_p, 1], probe_positions_local[i_p, 2]]
        )

        sensor_link_idx = links_info.links_idx[i_s]
        link_pos = dyn_state.links.pos[sensor_link_idx, i_b]
        link_quat = dyn_state.links.quat[sensor_link_idx, i_b]

        probe_pos = link_pos + gu.qd_transform_by_quat(probe_pos_local, link_quat)

        probe_radius = probe_radii[i_p]
        probe_radius_noise = probe_radii_noise[i_p]
        probe_radius_m = (
            func_noised_probe_radius(probe_radius, probe_radius_noise) if probe_radius_noise > gs.EPS else probe_radius
        )

        max_penetration_gt, max_penetration_m, signed_dist = _func_query_contact_depth_penetration_bvh(
            env_bvh_idx_a[i_b],
            i_b,
            i_s,
            probe_pos,
            probe_radius,
            probe_radius_m,
            bvh_nodes_a,
            bvh_morton_codes_a,
            sensor_candidate_geom_mask,
            dyn_state,
            dyn_info,
        )
        if is_split:
            # The collision faces are partitioned over two trees (see RaycastContext.activate). Each query answers
            # for its own nearest triangle, and penetration alone cannot decide between them - a farther inside
            # triangle out-penetrates a nearer outside one - so the globally nearest answer is the one with the
            # smaller signed-distance magnitude, taken wholesale.
            max_penetration_gt_b, max_penetration_m_b, signed_dist_b = _func_query_contact_depth_penetration_bvh(
                env_bvh_idx_b[i_b],
                i_b,
                i_s,
                probe_pos,
                probe_radius,
                probe_radius_m,
                bvh_nodes_b,
                bvh_morton_codes_b,
                sensor_candidate_geom_mask,
                dyn_state,
                dyn_info,
            )
            if qd.abs(signed_dist_b) < qd.abs(signed_dist):
                max_penetration_gt = max_penetration_gt_b
                max_penetration_m = max_penetration_m_b
        max_penetration_m = max_penetration_m * probe_gains[i_b, i_p]
        ground_truth_timeline[i_slot, i_b, cache_idx] = max_penetration_gt
        measured_timeline[i_slot, i_b, cache_idx] = max_penetration_m


@qd.kernel(fastcache=False)
def _kernel_kinematic_taxel_bvh(
    i_slot: int,
    measured_equals_gt: int,
    probe_sensor_idx: qd.types.ndarray(),
    env_bvh_idx_a: qd.types.ndarray(),
    env_bvh_idx_b: qd.types.ndarray(),
    sensor_probe_start: qd.types.ndarray(),
    n_probes_per_sensor: qd.types.ndarray(),
    probe_positions_local: qd.types.ndarray(),
    probe_radii: qd.types.ndarray(),
    probe_radii_noise: qd.types.ndarray(),
    probe_gains: qd.types.ndarray(),
    sensor_candidate_geom_mask: qd.Tensor,
    bvh_nodes_a: qd.template(),
    bvh_morton_codes_a: qd.template(),
    bvh_nodes_b: qd.template(),
    bvh_morton_codes_b: qd.template(),
    ground_truth_timeline: qd.Tensor,
    measured_timeline: qd.Tensor,
    dyn_state: array_class.DynState,
    dyn_info: array_class.DynInfo,
    links_info: array_class.SensorsLinksInfo,
    sensors_cache_start: qd.Tensor,
    taxel_info: KinematicTaxelInfo,
    is_split: qd.template(),
):
    total_n_probes = probe_positions_local.shape[0]
    n_batches = ground_truth_timeline.shape[1]

    for i_p, i_b in qd.ndrange(total_n_probes, n_batches):
        i_s = probe_sensor_idx[i_p]
        probe_idx_in_sensor = i_p - sensor_probe_start[i_s]
        cache_start = sensors_cache_start[i_s]
        n_probes = n_probes_per_sensor[i_s]
        force_start = cache_start + probe_idx_in_sensor * 3
        torque_start = cache_start + n_probes * 3 + probe_idx_in_sensor * 3

        if probe_radii[i_p] <= gs.qd_float(0.0):
            for j in qd.static(range(3)):
                ground_truth_timeline[i_slot, i_b, force_start + j] = gs.qd_float(0.0)
                ground_truth_timeline[i_slot, i_b, torque_start + j] = gs.qd_float(0.0)
                measured_timeline[i_slot, i_b, force_start + j] = gs.qd_float(0.0)
                measured_timeline[i_slot, i_b, torque_start + j] = gs.qd_float(0.0)
            continue

        probe_pos_local = qd.Vector(
            [probe_positions_local[i_p, 0], probe_positions_local[i_p, 1], probe_positions_local[i_p, 2]]
        )

        sensor_link_idx = links_info.links_idx[i_s]
        link_pos = dyn_state.links.pos[sensor_link_idx, i_b]
        link_quat = dyn_state.links.quat[sensor_link_idx, i_b]

        probe_pos = link_pos + gu.qd_transform_by_quat(probe_pos_local, link_quat)

        probe_radius = probe_radii[i_p]
        probe_radius_noise = probe_radii_noise[i_p]
        use_noised_radius = probe_radius_noise > gs.EPS
        probe_radius_m = (
            func_noised_probe_radius(probe_radius, probe_radius_noise) if use_noised_radius else probe_radius
        )

        (
            max_penetration_gt,
            contact_link_gt,
            contact_normal_gt,
            max_penetration_m,
            contact_link_m,
            contact_normal_m,
            signed_dist,
        ) = _func_query_contact_depth_bvh(
            env_bvh_idx_a[i_b],
            i_b,
            i_s,
            probe_pos,
            probe_radius,
            probe_radius_m,
            bvh_nodes_a,
            bvh_morton_codes_a,
            sensor_candidate_geom_mask,
            dyn_state,
            dyn_info,
        )
        if is_split:
            # See _kernel_contact_depth_probe_bvh for the two-tree fold: the globally nearest answer is the one
            # with the smaller signed-distance magnitude, taken wholesale so link and normal stay consistent.
            (
                max_penetration_gt_b,
                contact_link_gt_b,
                contact_normal_gt_b,
                max_penetration_m_b,
                contact_link_m_b,
                contact_normal_m_b,
                signed_dist_b,
            ) = _func_query_contact_depth_bvh(
                env_bvh_idx_b[i_b],
                i_b,
                i_s,
                probe_pos,
                probe_radius,
                probe_radius_m,
                bvh_nodes_b,
                bvh_morton_codes_b,
                sensor_candidate_geom_mask,
                dyn_state,
                dyn_info,
            )
            if qd.abs(signed_dist_b) < qd.abs(signed_dist):
                max_penetration_gt = max_penetration_gt_b
                contact_link_gt = contact_link_gt_b
                contact_normal_gt = contact_normal_gt_b
                max_penetration_m = max_penetration_m_b
                contact_link_m = contact_link_m_b
                contact_normal_m = contact_normal_m_b

        gained_pen_m = max_penetration_m * probe_gains[i_b, i_p]

        force_gt, torque_gt = _func_kinematic_spring_damper(
            i_b,
            sensor_link_idx,
            max_penetration_gt,
            contact_link_gt,
            contact_normal_gt,
            probe_pos,
            probe_pos_local,
            link_quat,
            taxel_info.normal_stiffness[i_s],
            taxel_info.normal_damping[i_s],
            taxel_info.normal_exponent[i_s],
            taxel_info.shear_scalar[i_s],
            taxel_info.twist_scalar[i_s],
            dyn_state,
        )
        for j in qd.static(range(3)):
            ground_truth_timeline[i_slot, i_b, force_start + j] = force_gt[j]
            ground_truth_timeline[i_slot, i_b, torque_start + j] = torque_gt[j]

        if measured_equals_gt == 1:
            for j in qd.static(range(3)):
                measured_timeline[i_slot, i_b, force_start + j] = force_gt[j]
                measured_timeline[i_slot, i_b, torque_start + j] = torque_gt[j]
        else:
            force_m, torque_m = _func_kinematic_spring_damper(
                i_b,
                sensor_link_idx,
                gained_pen_m,
                contact_link_m,
                contact_normal_m,
                probe_pos,
                probe_pos_local,
                link_quat,
                taxel_info.normal_stiffness[i_s],
                taxel_info.normal_damping[i_s],
                taxel_info.normal_exponent[i_s],
                taxel_info.shear_scalar[i_s],
                taxel_info.twist_scalar[i_s],
                dyn_state,
            )
            for j in qd.static(range(3)):
                measured_timeline[i_slot, i_b, force_start + j] = force_m[j]
                measured_timeline[i_slot, i_b, torque_start + j] = torque_m[j]


class ContactDepthProbeSensorArray(
    ViscoelasticHysteresisArrayMixin,
    ProbeSensorArrayMixin,
    ContactFilterArrayMixin,
    ContactPrefilterArrayMixin,
    ContactDepthQueryArrayMixin,
    RigidSensorArrayMixin,
    SimpleSensorArray[ContactDepthProbeOptions],
):
    """Array of every contact depth probe of the scene, reading the contact depth of each probe in meters."""

    def _get_return_format(self, options: ContactDepthProbeOptions) -> tuple[int, ...]:
        return np.shape(options.probe_local_pos)[:-1]

    def _get_cache_dtype(self):
        return gs.qd_float

    def _update_current_timestep_data(self, ground_truth_slot_0: torch.Tensor, measured_slot_0: torch.Tensor):
        solver = self.solver
        state = self.sensors_state
        i_slot = int(self._measured_timeline.idx)
        if (self.contact_depth_query or "sdf") == "sdf":
            _kernel_build_sensor_geom_idx(
                self.filter_links_idx, solver.collider.collider_state, self.prefilter_state, self.links_info
            )
            _kernel_contact_depth_probe(
                i_slot,
                self.probe_sensor_idx,
                self.sensor_probe_start,
                self.probe_positions,
                self.probe_radii,
                self.probe_radii_noise,
                self.probe_gains,
                state.ground_truth_timeline,
                state.measured_timeline,
                solver.dyn_state,
                self.prefilter_state,
                solver.dyn_info,
                solver.collider.collider_info,
                self.links_info,
                self.sensors_cache_start,
            )
        else:
            _kernel_build_sensor_contact_idx(
                self.filter_links_idx, solver.collider.collider_state, self.prefilter_state, self.links_info
            )
            _kernel_build_sensor_candidate_geom_mask(
                self.sensor_candidate_geom_mask, solver.collider.collider_state, self.prefilter_state, self.links_info
            )
            collision_bvh_contexts = self._raycast.collision_bvh_contexts
            entry_a, entry_b = collision_bvh_contexts[0], collision_bvh_contexts[-1]
            _kernel_contact_depth_probe_bvh(
                i_slot,
                self.probe_sensor_idx,
                entry_a.env_bvh_idx,
                entry_b.env_bvh_idx,
                self.sensor_probe_start,
                self.probe_positions,
                self.probe_radii,
                self.probe_radii_noise,
                self.probe_gains,
                self.sensor_candidate_geom_mask,
                entry_a.bvh.nodes,
                entry_a.bvh.morton_codes,
                entry_b.bvh.nodes,
                entry_b.bvh.morton_codes,
                state.ground_truth_timeline,
                state.measured_timeline,
                solver.dyn_state,
                solver.dyn_info,
                self.links_info,
                self.sensors_cache_start,
                is_split=entry_b is not entry_a,
            )
        # The torch work of the step reads the slots the kernels wrote (see SimpleSensorArray)
        if gs.backend == gs.metal:
            qd.sync()

    def _draw_debug(self, i_s: int, context: "RasterizerContext"):
        def mask(envs_idx):
            depth = self.read(i_s, envs_idx, is_ground_truth=True)
            if self.history_lengths[i_s] > 0:
                depth = depth.select(1 if self._sim.n_envs > 0 else 0, -1)
            return depth >= gs.EPS

        self._draw_debug_probes(i_s, context, self._tactile_color_groups_fn(i_s, mask))


class ContactDepthProbeSensor(
    ProbeSensorMixin, LinkAttachedSensorMixin, SimpleSensor[ContactDepthProbeOptions, ContactDepthProbeSensorArray]
):
    """Sensor reading the contact depth of each of its probes, in meters."""


class ContactProbeSensorArray(ContactDepthProbeSensorArray):
    """
    Array of every contact probe of the scene, reading a boolean contact per probe with an optional Schmitt-trigger
    hysteresis.

    It shares the kernel of the depth probes. The contact bit latches on when the depth exceeds ``contact_threshold``
    and releases when the depth drops to ``release_threshold`` or below. With ``release_threshold`` unset, its default,
    it equals ``contact_threshold`` and the latch reduces to a stateless threshold. The latch state comes from the
    return-space ring of each branch, so the ground truth (GT) and measured branches latch independently and reset with
    the environment (the ring is zeroed on reset).
    """

    def build(self):
        super().build()

        sensors_options = [sensor.options for sensor in self._sensors]
        self.contact_threshold = torch.tensor(
            [sensor_options.contact_threshold for sensor_options in sensors_options],
            dtype=gs.tc_float,
            device=gs.device,
        )
        # The latch releases at the contact threshold when no release threshold is set, a stateless threshold
        self.release_threshold = torch.tensor(
            [
                sensor_options.contact_threshold
                if sensor_options.release_threshold is None
                else sensor_options.release_threshold
                for sensor_options in sensors_options
            ],
            dtype=gs.tc_float,
            device=gs.device,
        )
        # The gate levels per cache column, one column per probe in probe order
        cache_sizes = torch.tensor(self.cache_sizes, device=gs.device)
        self.enter_row = torch.repeat_interleave(self.contact_threshold, cache_sizes)
        self.exit_row = torch.repeat_interleave(self.release_threshold, cache_sizes)

    def _get_cache_dtype(self):
        return gs.qd_bool

    def _get_intermediate_dtype(self):
        return gs.qd_float

    def _post_process(self, tensor: torch.Tensor, timeline: "TensorRingBuffer", *, is_measured: bool) -> torch.Tensor:
        above_enter = tensor > self.enter_row.unsqueeze(0)
        above_exit = tensor > self.exit_row.unsqueeze(0)
        prev_state = timeline.at(0, copy=False)
        return above_enter | (prev_state & above_exit)

    def _draw_debug(self, i_s: int, context: "RasterizerContext"):
        def mask(envs_idx):
            contact = self.read(i_s, envs_idx, is_ground_truth=True)
            if self.history_lengths[i_s] > 0:
                contact = contact.select(1 if self._sim.n_envs > 0 else 0, -1)
            return contact

        self._draw_debug_probes(i_s, context, self._tactile_color_groups_fn(i_s, mask))


class ContactProbeSensor(
    ProbeSensorMixin, LinkAttachedSensorMixin, SimpleSensor[ContactProbeOptions, ContactProbeSensorArray]
):
    """
    Sensor reading a boolean contact per probe, with an optional Schmitt-trigger hysteresis (see
    ContactProbeSensorArray).
    """


class KinematicTaxelReturnType(NamedTuple):
    """Estimated contact force and torque per probe in the link frame, from the kinematic spring-damper model."""

    force: torch.Tensor
    torque: torch.Tensor


class KinematicTaxelSensorArray(
    ViscoelasticHysteresisArrayMixin,
    SpatialCrosstalkArrayMixin,
    ProbeSensorArrayMixin,
    ContactFilterArrayMixin,
    ContactPrefilterArrayMixin,
    ContactDepthQueryArrayMixin,
    RigidSensorArrayMixin,
    SimpleSensorArray[KinematicTaxelOptions, KinematicTaxelReturnType],
):
    """Array of every kinematic taxel of the scene: spring-damper force and torque per probe from contact geometry
    and relative motion."""

    # Two channel groups: force xyz followed by torque xyz (probe-major within each group). See
    # ``ProbeSensorArrayMixin._taxel_channel_groups`` for how this drives dead-taxel cache-col -> probe mapping.
    _taxel_channel_groups = 2

    def build(self):
        super().build()

        sensors_options = [sensor.options for sensor in self._sensors]
        self.taxel_info = get_kinematic_taxel_info(self.n_sensors)
        info = self.taxel_info
        normal_stiffness = qd_to_torch(info.normal_stiffness, copy=False)
        normal_stiffness[:] = torch.tensor([o.normal_stiffness for o in sensors_options], dtype=gs.tc_float)
        normal_damping = qd_to_torch(info.normal_damping, copy=False)
        normal_damping[:] = torch.tensor([o.normal_damping for o in sensors_options], dtype=gs.tc_float)
        normal_exponent = qd_to_torch(info.normal_exponent, copy=False)
        normal_exponent[:] = torch.tensor([o.normal_exponent for o in sensors_options], dtype=gs.tc_float)
        shear_scalar = qd_to_torch(info.shear_scalar, copy=False)
        shear_scalar[:] = torch.tensor([o.shear_scalar for o in sensors_options], dtype=gs.tc_float)
        twist_scalar = qd_to_torch(info.twist_scalar, copy=False)
        twist_scalar[:] = torch.tensor([o.twist_scalar for o in sensors_options], dtype=gs.tc_float)

    @property
    def data(self) -> Iterator[DataItem]:
        yield from super().data
        yield from array_class.iter_data(self.taxel_info, "taxel_info")

    def _get_return_format(self, options: KinematicTaxelOptions) -> tuple[tuple[int, ...], ...]:
        shape = (*np.shape(options.probe_local_pos)[:-1], 3)
        return shape, shape

    def _get_cache_dtype(self):
        return gs.qd_float

    def _update_current_timestep_data(self, ground_truth_slot_0: torch.Tensor, measured_slot_0: torch.Tensor):
        solver = self.solver
        state = self.sensors_state
        i_slot = int(self._measured_timeline.idx)
        # The measured branch is provably identical to GT (and the kernel can skip recomputing it) when no probe
        # has a noised sensing radius and no probe has a non-unit measured-branch gain.
        measured_equals_gt = int(not self.has_any_probe_radius_noise and not self.has_any_probe_gain)
        if (self.contact_depth_query or "sdf") == "sdf":
            _kernel_build_sensor_geom_idx(
                self.filter_links_idx, solver.collider.collider_state, self.prefilter_state, self.links_info
            )
            _kernel_kinematic_taxel(
                i_slot,
                measured_equals_gt,
                self.probe_sensor_idx,
                self.sensor_probe_start,
                self.n_probes_per_sensor,
                self.probe_positions,
                self.probe_radii,
                self.probe_radii_noise,
                self.probe_gains,
                state.ground_truth_timeline,
                state.measured_timeline,
                solver.dyn_state,
                self.prefilter_state,
                solver.dyn_info,
                solver.rigid_info,
                solver.collider.collider_info,
                self.links_info,
                self.sensors_cache_start,
                self.taxel_info,
                solver.collider.collider_config,
                eps=gs.EPS,
            )
        else:
            _kernel_build_sensor_contact_idx(
                self.filter_links_idx, solver.collider.collider_state, self.prefilter_state, self.links_info
            )
            _kernel_build_sensor_candidate_geom_mask(
                self.sensor_candidate_geom_mask, solver.collider.collider_state, self.prefilter_state, self.links_info
            )
            collision_bvh_contexts = self._raycast.collision_bvh_contexts
            entry_a, entry_b = collision_bvh_contexts[0], collision_bvh_contexts[-1]
            _kernel_kinematic_taxel_bvh(
                i_slot,
                measured_equals_gt,
                self.probe_sensor_idx,
                entry_a.env_bvh_idx,
                entry_b.env_bvh_idx,
                self.sensor_probe_start,
                self.n_probes_per_sensor,
                self.probe_positions,
                self.probe_radii,
                self.probe_radii_noise,
                self.probe_gains,
                self.sensor_candidate_geom_mask,
                entry_a.bvh.nodes,
                entry_a.bvh.morton_codes,
                entry_b.bvh.nodes,
                entry_b.bvh.morton_codes,
                state.ground_truth_timeline,
                state.measured_timeline,
                solver.dyn_state,
                solver.dyn_info,
                self.links_info,
                self.sensors_cache_start,
                self.taxel_info,
                is_split=entry_b is not entry_a,
            )
        # The torch work of the step reads the slots the kernels wrote (see SimpleSensorArray)
        if gs.backend == gs.metal:
            qd.sync()

    def _draw_debug(self, i_s: int, context: "RasterizerContext"):
        def mask(envs_idx):
            force = self.read(i_s, envs_idx, is_ground_truth=True).force
            if self.history_lengths[i_s] > 0:
                force = force.select(1 if self._sim.n_envs > 0 else 0, -1)
            return torch.linalg.norm(force, dim=-1) >= gs.EPS

        self._draw_debug_probes(i_s, context, self._tactile_color_groups_fn(i_s, mask))


class KinematicTaxelSensor(
    ProbeSensorMixin,
    LinkAttachedSensorMixin,
    SimpleSensor[KinematicTaxelOptions, KinematicTaxelSensorArray],
):
    """
    Sensor reading the spring-damper force and torque of each of its probes from the contact geometry and the relative
    motion.
    """
