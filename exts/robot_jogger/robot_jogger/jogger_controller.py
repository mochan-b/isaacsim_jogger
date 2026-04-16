"""
Jogger Controller
Handles the interactive dragging of the ball and IK-based robot control
"""

import numpy as np
import carb
import carb.input
import omni.appwindow
import omni.timeline
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade, Sdf
from omni.isaac.core.utils.stage import get_current_stage
from omni.isaac.core.utils.prims import get_prim_at_path, delete_prim
from omni.isaac.core.articulations import Articulation
from omni.isaac.core.utils.types import ArticulationAction
from omni.isaac.core.utils.rotations import quat_to_euler_angles
from omni.isaac.core.utils.numpy.rotations import rot_matrices_to_quats
import omni.kit.viewport.utility as viewport_utils


_CALIB_DELTA = 0.03   # rad — joint perturbation used to probe the Jacobian
_MAX_STEP    = 0.02   # rad — max joint angle change per physics step
_MIN_ERROR   = 0.003  # m   — stop IK when closer than this
_MIN_ROT_ERROR = 0.08 # rad — stop orientation IK when closer than this
_SETTLE_POS_ERROR = 0.008  # m — close enough to stop nudging drives
_SETTLE_ROT_ERROR = 0.12   # rad — close enough orientation to hold
_WAKE_POS_ERROR = 0.015    # m — error required to resume solving after settling
_WAKE_ROT_ERROR = 0.20     # rad — orientation error required to resume solving after settling
_SETTLE_JOINT_VEL = 0.05   # rad/s — require low motion before locking in place
_ROT_TASK_START_ERROR = 0.05  # m — only prioritize orientation when position is mostly settled
_MAX_ROT_ERROR_STEP = 0.25    # rad — cap orientation correction per step
_TASK_GAIN   = 0.35   # unitless — conservative task-space gain for stability
_ROT_GAIN    = 0.08   # unitless — lower gain for orientation than translation
_LULA_SETTLE_DELAY = 0.15     # s   — wait briefly for target motion to stop
_LULA_RETRY_INTERVAL = 0.35   # s   — re-attempt Lula while the target is stationary
_GLOBAL_IK_POS_TRIGGER = 0.12     # m   — switch to full IK when the target is far away
_GLOBAL_IK_ROT_TRIGGER = 0.45     # rad — switch to full IK when orientation jumps significantly
_GLOBAL_IK_POS_RELEASE = 0.035    # m   — hand back to local DLS once position is near the goal
_GLOBAL_IK_ROT_RELEASE = 0.16     # rad — hand back once orientation is near enough
_GLOBAL_IK_RETRY_INTERVAL = 0.12  # s   — refresh the full IK target while the user keeps moving the ball
_MIN_BALL_TRANSPARENCY = 0.01
_MAX_BALL_TRANSPARENCY = 0.95
_DEFAULT_BALL_COLOR = (1.0, 0.5, 0.0)
_DEFAULT_BALL_SHAPE = "sphere"
_BALL_SHAPES = ("sphere", "cube", "cone", "disc", "flat_arrow")


def _normalize_quat(quat: np.ndarray) -> np.ndarray:
    quat = np.array(quat, dtype=float)
    norm = np.linalg.norm(quat)
    if norm < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    return quat / norm


def _quat_conjugate(quat: np.ndarray) -> np.ndarray:
    quat = _normalize_quat(quat)
    return np.array([quat[0], -quat[1], -quat[2], -quat[3]], dtype=float)


def _quat_multiply(lhs: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    lw, lx, ly, lz = _normalize_quat(lhs)
    rw, rx, ry, rz = _normalize_quat(rhs)
    return np.array(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        dtype=float,
    )


def _quat_distance(lhs: np.ndarray, rhs: np.ndarray) -> float:
    lhs = _normalize_quat(lhs)
    rhs = _normalize_quat(rhs)
    dot = float(np.clip(abs(lhs @ rhs), 0.0, 1.0))
    return 2.0 * np.arccos(dot)


def _quat_slerp(lhs: np.ndarray, rhs: np.ndarray, alpha: float) -> np.ndarray:
    lhs = _normalize_quat(lhs)
    rhs = _normalize_quat(rhs)
    dot = float(lhs @ rhs)
    if dot < 0.0:
        rhs = -rhs
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        return _normalize_quat(lhs + alpha * (rhs - lhs))
    theta_0 = np.arccos(dot)
    theta = theta_0 * alpha
    sin_theta = np.sin(theta)
    sin_theta_0 = np.sin(theta_0)
    s0 = np.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0
    return _normalize_quat((s0 * lhs) + (s1 * rhs))


def _quat_to_rotvec(quat: np.ndarray) -> np.ndarray:
    quat = _normalize_quat(quat)
    if quat[0] < 0.0:
        quat = -quat
    vec = quat[1:]
    vec_norm = np.linalg.norm(vec)
    if vec_norm < 1e-8:
        return 2.0 * vec
    angle = 2.0 * np.arctan2(vec_norm, quat[0])
    return vec * (angle / vec_norm)


def _quat_to_rot_matrix(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = _normalize_quat(quat)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = np.array(vector, dtype=float)
    return np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=float,
    )


def _orientation_error(current_quat: np.ndarray, target_quat: np.ndarray) -> np.ndarray:
    quat_error = _quat_multiply(target_quat, _quat_conjugate(current_quat))
    return _quat_to_rotvec(quat_error)


def _np_quat_to_gf(quat: np.ndarray) -> Gf.Quatf:
    quat = _quat_conjugate(quat)
    return Gf.Quatf(float(quat[0]), Gf.Vec3f(float(quat[1]), float(quat[2]), float(quat[3])))


class JoggerController:
    """Controls robot jogging via a draggable target ball at the end effector."""

    _STATE_CALIBRATING = "calibrating"
    _STATE_READY       = "ready"

    def __init__(
        self,
        robot_prim_path: str,
        end_effector_path: str = "",
        ball_size: float = 0.05,
        ball_transparency: float = 0.3,
        ball_color=None,
        ball_shape: str = _DEFAULT_BALL_SHAPE,
        instance_id: str = "",
    ):
        self._robot_prim_path   = robot_prim_path
        self._end_effector_path = end_effector_path
        self._ball_size         = ball_size
        self._ball_transparency = ball_transparency
        self._ball_color        = self._sanitize_ball_color(ball_color)
        self._ball_shape        = self._sanitize_ball_shape(ball_shape)
        self._enabled           = False

        # Marker lives at scene root so world-space coordinates work directly.
        # Placing it as a child of the robot would require local→world conversion.
        # instance_id makes paths unique so multiple controllers can coexist.
        _suffix = f"_{instance_id}" if instance_id else ""
        self._ball_path = f"/World/jogger{_suffix}"
        self._ball_material_root_path = f"/World/jogger_materials{_suffix}"
        self._ball_opacity_inputs = []
        self._ball_color_inputs = []
        self._ball_visual_prims = {}

        self._robot = None
        self._stage = get_current_stage()
        self._articulation_prim_path = None
        self._joint_lower_limits = None
        self._joint_upper_limits = None
        self._ee_body_name = None
        self._ee_pose_path = None
        self._ee_body_to_tool_pos = None
        self._ee_body_to_tool_quat = None
        self._ee_jacobian_index = None
        self._use_sim_jacobian = False
        self._lula_solver = None
        self._lula_frame_name = None
        self._lula_enabled = False
        self._lula_hold_action = None
        self._lula_hold_kind = None
        self._lula_hold_uses_orientation = False
        self._lula_settle_pending = False
        self._lula_time_since_attempt = 0.0
        self._lula_retarget_time_since_attempt = _GLOBAL_IK_RETRY_INTERVAL

        # Kinematic (no-Play) mode state
        self._kinematic_mode = False
        self._physx_iface = None
        self._physx_sim_view = None   # omni.physics.tensors simulation view for tensor API
        self._physx_started_by_us = False
        self._sim_elapsed_time = 0.0
        self._deferred_kinematic_init = False      # True when robot init must wait for first update()
        self._deferred_kinematic_init_frames = 0  # frames attempted so far

        # Drag state
        self._is_dragging            = False
        self._target_position        = None   # world-space target the robot chases
        self._target_orientation     = None   # world-space target orientation (quat wxyz)
        self._filtered_target_position = None
        self._filtered_target_orientation = None
        self._holding_setpoint = False
        self._hold_requires_orientation = True
        self._ball_sync_pending = False
        self._stable_target_time = 0.0

        # Input subscription handles
        self._input_iface    = None
        self._keyboard       = None
        self._mouse          = None
        self._keyboard_sub   = None
        self._mouse_sub      = None
        self._ctrl_held      = False
        self._last_mouse_pos = None

        # IK state
        self._state       = self._STATE_CALIBRATING
        self._jacobian    = None   # (6, n_joints)
        self._prev_joints = None
        self._prev_ee_pos = None

        # Calibration phase bookkeeping
        self._calib_probe       = 0
        self._calib_reading     = False   # True = waiting to read response next step
        self._calib_base_joints = None
        self._calib_base_ee     = None
        self._calib_base_ee_quat = None
        self._calib_jacobian    = None

        self._setup_robot()
        self._create_ball()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _setup_robot(self):
        if self._stage is None:
            raise RuntimeError("No USD stage is open")

        robot_prim = self._stage.GetPrimAtPath(self._robot_prim_path)
        if not robot_prim or not robot_prim.IsValid():
            raise RuntimeError(f"Robot path does not exist: {self._robot_prim_path}")

        if self._end_effector_path:
            ee_prim = self._stage.GetPrimAtPath(self._end_effector_path)
            if not ee_prim or not ee_prim.IsValid():
                raise RuntimeError(f"End effector path does not exist: {self._end_effector_path}")

        self._articulation_prim_path = self._resolve_articulation_prim_path(robot_prim)
        if self._articulation_prim_path is None:
            raise RuntimeError(
                f"Could not find an articulation root under '{self._robot_prim_path}'. "
                "Select the robot container or articulation root prim."
            )

        self._robot = None
        carb.log_info(
            f"Robot validated: requested '{self._robot_prim_path}', articulation root '{self._articulation_prim_path}'"
        )

    def _ensure_robot_initialized(self):
        if self._robot is None:
            try:
                self._robot = Articulation(prim_path=self._articulation_prim_path)
            except AttributeError as exc:
                if "link_names" in str(exc):
                    raise RuntimeError(
                        f"Articulation metadata is not ready for '{self._articulation_prim_path}'. "
                        "Wait a moment after starting jogging before enabling."
                    ) from exc
                raise
            carb.log_info(f"Robot articulation created: {self._articulation_prim_path}")

        if not self._robot.handles_initialized:
            self._initialize_robot_handles()

    def _initialize_robot_handles(self):
        """Call robot.initialize(), optionally passing the physics sim view.

        Isaac's ArticulationView reads the global SimulationManager physics
        view while initializing, so make sure that view exists in both Play
        and kinematic-preview modes.
        """
        sim_view = self._physx_sim_view if self._kinematic_mode else None
        if sim_view is None:
            sim_view = self._ensure_simulation_manager_view()

        try:
            if sim_view is not None:
                self._robot.initialize(physics_sim_view=sim_view)
            else:
                self._robot.initialize()
        except TypeError:
            # Some Isaac Sim versions do not accept physics_sim_view; fall back.
            try:
                self._robot.initialize()
            except AttributeError as exc:
                if "link_names" in str(exc):
                    raise RuntimeError(
                        f"Articulation metadata is not ready for '{self._articulation_prim_path}'. "
                        "Wait a moment after starting jogging before enabling."
                    ) from exc
                raise
        except AttributeError as exc:
            if "link_names" in str(exc):
                raise RuntimeError(
                    f"Articulation metadata is not ready for '{self._articulation_prim_path}'. "
                    "Wait a moment after starting jogging before enabling."
                ) from exc
            raise

    def _ensure_simulation_manager_view(self):
        try:
            from isaacsim.core.simulation_manager import SimulationManager

            sim_view = SimulationManager.get_physics_sim_view()
            if sim_view is None:
                try:
                    SimulationManager._create_simulation_view(None)
                except Exception as exc:
                    carb.log_warn(f"Jogger: SimulationManager view creation failed ({exc}); trying tensor fallback")

                sim_view = SimulationManager.get_physics_sim_view()

            if sim_view is None:
                import omni.physics.tensors as _tensors
                last_error = None
                for frontend in ("numpy", "np", "torch", "warp"):
                    try:
                        sim_view = _tensors.create_simulation_view(frontend)
                        if sim_view is not None:
                            carb.log_info(f"Jogger: created physics simulation view with '{frontend}' frontend")
                            break
                    except Exception as exc:
                        last_error = exc
                if sim_view is None:
                    raise RuntimeError(last_error or "create_simulation_view returned None")
                SimulationManager._physics_sim_view = sim_view
                SimulationManager._simulation_view_created = True

            sim_view.set_subspace_roots("/")
            return sim_view
        except Exception as exc:
            carb.log_warn(f"Jogger: could not ensure physics simulation view ({exc})")
            return None

    def _resolve_articulation_prim_path(self, robot_prim: Usd.Prim):
        for prim in Usd.PrimRange(robot_prim):
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                return prim.GetPath().pathString

        prim = robot_prim.GetParent()
        while prim and prim.IsValid():
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                return prim.GetPath().pathString
            prim = prim.GetParent()

        return None

    def _create_ball(self):
        # Remove old marker paths so the user doesn't see duplicates.
        for legacy_path in (
            "/World/jogger_ball",
            "/World/jogger_ball_materials",
            f"{self._robot_prim_path}/jogger_ball",
        ):
            if legacy_path != self._ball_path and self._stage.GetPrimAtPath(legacy_path):
                delete_prim(legacy_path)

        if self._stage.GetPrimAtPath(self._ball_path):
            delete_prim(self._ball_path)
        if self._stage.GetPrimAtPath(self._ball_material_root_path):
            delete_prim(self._ball_material_root_path)

        self._ball_opacity_inputs = []
        self._ball_color_inputs = []
        self._ball_visual_prims = {}
        opacity = self._ball_opacity()
        UsdGeom.Scope.Define(self._stage, self._ball_material_root_path)
        marker_root = UsdGeom.Xform.Define(self._stage, self._ball_path)
        self._ball_prim = marker_root.GetPrim()
        UsdGeom.Xform.Define(self._stage, f"{self._ball_path}/visuals")
        for shape in _BALL_SHAPES:
            visual_prim = self._create_ball_visual(f"{self._ball_path}/visuals/{shape}", shape)
            self._ball_visual_prims[shape] = visual_prim
            self._set_prim_display_color(visual_prim, self._ball_color)
            self._set_prim_display_opacity(visual_prim, opacity)
            self._set_prim_visibility(visual_prim, shape == self._ball_shape)
            self._bind_preview_material(
                visual_prim,
                self._create_preview_material(
                    f"ball_{shape}",
                    self._ball_color,
                    opacity,
                    track_color=True,
                ),
            )

        # No physics APIs — the ball is a purely visual target marker.
        # Applying CollisionAPI makes it a static physics collider, and the
        # physics engine then owns its transform and overrides our per-step
        # translate updates, causing the snapping.

        xformable = UsdGeom.Xformable(self._ball_prim)
        self._translate_op = xformable.AddTranslateOp()
        self._translate_op.Set(Gf.Vec3d(0.0, 0.0, 0.0))
        self._orient_op = xformable.AddOrientOp()
        self._orient_op.Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))

        axis_specs = (
            ("x_axis", (1.0, 0.2, 0.2), Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 1, 0), 90.0).GetQuat()), Gf.Vec3d(self._ball_size, 0.0, 0.0)),
            ("y_axis", (0.2, 1.0, 0.2), Gf.Quatf(Gf.Rotation(Gf.Vec3d(1, 0, 0), -90.0).GetQuat()), Gf.Vec3d(0.0, self._ball_size, 0.0)),
            ("z_axis", (0.2, 0.4, 1.0), Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)), Gf.Vec3d(0.0, 0.0, self._ball_size)),
        )
        axis_radius = max(self._ball_size * 0.12, 0.003)
        axis_length = self._ball_size * 1.8
        for axis_name, color, orient, offset in axis_specs:
            axis = UsdGeom.Cylinder.Define(self._stage, f"{self._ball_path}/{axis_name}")
            axis.CreateRadiusAttr(axis_radius)
            axis.CreateHeightAttr(axis_length)
            axis.CreateDisplayColorAttr([color])
            self._set_prim_display_opacity(axis.GetPrim(), opacity)
            self._bind_preview_material(
                axis.GetPrim(),
                self._create_preview_material(axis_name, color, opacity),
            )
            axis_xf = UsdGeom.Xformable(axis.GetPrim())
            axis_xf.AddTranslateOp().Set(offset)
            axis_xf.AddOrientOp().Set(orient)

        carb.log_info(f"Jogger marker created at: {self._ball_path}")

    # ------------------------------------------------------------------
    # Enable / Disable
    # ------------------------------------------------------------------

    def enable(self, kinematic: bool = False):
        self._kinematic_mode = kinematic

        if not kinematic and not omni.timeline.get_timeline_interface().is_playing():
            raise RuntimeError(
                "Simulation is not playing. Press Play in Isaac Sim, then enable jogging.\n"
                "Alternatively, select 'Kinematic (no Play needed)' mode to jog without Play."
            )

        if self._articulation_prim_path is None:
            raise RuntimeError("Robot not loaded")

        if kinematic and not omni.timeline.get_timeline_interface().is_playing():
            self._initialize_target_from_stage_pose()
            self._start_physx_preview()
            # Defer robot init to the first update() frame.  The PhysX tensor
            # API (needed by Articulation.initialize()) is not ready until after
            # one full app-update cycle following start_simulation().
            self._deferred_kinematic_init = True
            self._deferred_kinematic_init_frames = 0
        else:
            self._deferred_kinematic_init = False
            self._ensure_robot_initialized()
            self._configure_solver()

        if not self._deferred_kinematic_init:
            # First enable snaps to the current EE. Re-enabling preserves the
            # existing target marker so toggling jogging does not move the goal.
            if self._target_position is None or self._target_orientation is None:
                ee_pos, ee_quat, _ = self._get_end_effector_transform()
                if ee_pos is not None and ee_quat is not None:
                    self._target_position = ee_pos.copy()
                    self._target_orientation = ee_quat.copy()
            else:
                ball_pos, ball_quat = self._get_ball_pose()
                if ball_pos is not None and ball_quat is not None:
                    self._target_position = ball_pos.copy()
                    self._target_orientation = ball_quat.copy()

            if self._target_position is not None and self._target_orientation is not None:
                self._filtered_target_position = self._target_position.copy()
                self._filtered_target_orientation = self._target_orientation.copy()
                self._move_ball(self._target_position, self._target_orientation)
                self._ball_sync_pending = False
                self._holding_setpoint = False
                self._hold_requires_orientation = True
                self._mark_target_dirty()

            # Reset IK / calibration state
            self._state             = self._STATE_READY if self._use_sim_jacobian else self._STATE_CALIBRATING
            self._jacobian          = None
            self._prev_joints       = None
            self._prev_ee_pos       = None
            self._calib_probe       = 0
            self._calib_reading     = False
            self._calib_base_joints = None
            self._calib_base_ee     = None
            self._calib_base_ee_quat = None
            self._calib_jacobian    = None

        # Subscribe to input
        self._input_iface = carb.input.acquire_input_interface()
        app_window = omni.appwindow.get_default_app_window()
        self._keyboard = app_window.get_keyboard()
        self._mouse    = app_window.get_mouse()
        self._keyboard_sub = self._input_iface.subscribe_to_keyboard_events(
            self._keyboard, self._on_keyboard_event
        )
        self._mouse_sub = self._input_iface.subscribe_to_mouse_events(
            self._mouse, self._on_mouse_event
        )

        self._enabled = True
        if self._deferred_kinematic_init:
            carb.log_info("Jogger enabled (kinematic) — waiting for physics to prime, then will jog")
        elif self._use_sim_jacobian:
            carb.log_info("Jogger enabled — using articulation Jacobian, ready to jog")
        else:
            carb.log_info("Jogger enabled — calibrating Jacobian, then move the marker to jog")

    def _initialize_target_from_stage_pose(self) -> bool:
        """Place the target at the selected EE prim using only USD transforms."""
        pose_path = self._end_effector_path or self._articulation_prim_path or self._robot_prim_path
        ee_pos, ee_quat, _ = self._get_prim_world_transform(pose_path)
        if ee_pos is None or ee_quat is None:
            return False

        self._target_position = ee_pos.copy()
        self._target_orientation = ee_quat.copy()
        self._filtered_target_position = self._target_position.copy()
        self._filtered_target_orientation = self._target_orientation.copy()
        self._move_ball(self._target_position, self._target_orientation)
        self._ball_sync_pending = False
        self._holding_setpoint = False
        self._hold_requires_orientation = True
        self._mark_target_dirty()
        return True

    def disable(self):
        self._bake_and_stop_physx_preview()
        self._deferred_kinematic_init = False
        self._deferred_kinematic_init_frames = 0

        self._enabled     = False
        self._is_dragging = False
        self._ctrl_held   = False
        self._last_mouse_pos = None
        self._target_position = None
        self._filtered_target_position = None
        self._target_orientation = None
        self._filtered_target_orientation = None
        self._holding_setpoint = False
        self._hold_requires_orientation = True
        self._stable_target_time = 0.0
        self._clear_lula_hold_action()
        self._lula_settle_pending = False
        self._lula_time_since_attempt = 0.0
        self._lula_retarget_time_since_attempt = _GLOBAL_IK_RETRY_INTERVAL

        if self._input_iface is not None:
            if self._keyboard_sub is not None:
                self._input_iface.unsubscribe_to_keyboard_events(
                    self._keyboard, self._keyboard_sub
                )
                self._keyboard_sub = None
            if self._mouse_sub is not None:
                self._input_iface.unsubscribe_to_mouse_events(
                    self._mouse, self._mouse_sub
                )
                self._mouse_sub = None
            self._input_iface = None

        carb.log_info("Jogger disabled")

    def is_enabled(self):
        return self._enabled

    # ------------------------------------------------------------------
    # Kinematic (no-Play) physics helpers
    # ------------------------------------------------------------------

    def _start_physx_preview(self):
        """Start the PhysX simulation engine without pressing Play.

        Sets _physx_started_by_us so we know to bake and stop later.
        Raises RuntimeError when omni.physx is unavailable.
        """
        try:
            import omni.physx as _omni_physx
            from isaacsim.core.simulation_manager import SimulationManager

            self._physx_iface = _omni_physx.acquire_physx_interface()
            SimulationManager.initialize_physics()
            if not self._physx_iface.is_running():
                self._physx_iface.start_simulation()

            # Take one priming step so the physics tensor API becomes ready.
            # omni.physics.tensors.create_simulation_view() returns None until
            # at least one simulation step has been taken.
            self._physx_iface.update_simulation(1.0 / 120.0, 0.0)
            self._sim_elapsed_time = 1.0 / 120.0

            self._physx_sim_view = self._ensure_simulation_manager_view()

            self._physx_started_by_us = True
            carb.log_info("Jogger: physics preview started (kinematic mode)")
        except Exception as exc:
            self._physx_iface = None
            self._physx_sim_view = None
            self._physx_started_by_us = False
            raise RuntimeError(
                f"Kinematic mode requires omni.physx (failed to acquire interface: {exc})"
            ) from exc

    def _bake_and_stop_physx_preview(self):
        """Stop the kinematic physics preview.

        Called from disable().  Safe to call even when no preview is running.
        If the timeline is already playing (user pressed Play while kinematic
        jogging) we do NOT stop the simulation — we just clear our flag.
        """
        if not self._physx_started_by_us or self._physx_iface is None:
            return

        is_playing = omni.timeline.get_timeline_interface().is_playing()

        if not is_playing:
            saved_joint_positions = None
            if self._robot and self._robot.handles_initialized:
                try:
                    saved_joint_positions = self._robot.get_joint_positions()
                except Exception:
                    pass

            try:
                if hasattr(self._physx_iface, "release_physics_objects"):
                    self._physx_iface.release_physics_objects()
                elif hasattr(self._physx_iface, "reset_simulation"):
                    self._physx_iface.reset_simulation()
                try:
                    from isaacsim.core.simulation_manager import SimulationManager
                    SimulationManager._physics_sim_view = None
                    SimulationManager._physics_sim_view__warp = None
                    SimulationManager._simulation_view_created = False
                except Exception:
                    pass
                carb.log_info("Jogger: physics preview released")
            except Exception as exc:
                carb.log_warn(f"Jogger: releasing physics preview failed ({exc})")

            if saved_joint_positions is not None:
                self._write_joint_positions_to_usd(saved_joint_positions)

            # release_physics_objects invalidates the tensor articulation view.
            # Force the next enable to create fresh handles against the new
            # SimulationManager physics view instead of reusing dead handles.
            self._robot = None

        self._physx_started_by_us = False
        self._physx_iface = None
        self._physx_sim_view = None
        self._sim_elapsed_time = 0.0

    def _advance_physx(self, dt: float):
        """Push kinematic articulation FK to USD without advancing dynamics."""
        if self._physx_iface is None:
            return
        try:
            self._sync_kinematic_transforms()
        except Exception as exc:
            carb.log_warn(f"Jogger: physx step failed ({exc}); disabling kinematic mode")
            self._physx_started_by_us = False
            self._physx_iface = None

    def _sync_kinematic_transforms(self):
        self._update_articulations_kinematic()
        if self._physx_iface is not None and hasattr(self._physx_iface, "update_transformations"):
            self._physx_iface.update_transformations(True, True, False, False)

    # ------------------------------------------------------------------
    # Pose persistence helpers
    # ------------------------------------------------------------------

    def _find_body_prim_path(self, body_name: str) -> str:
        """Locate a link prim by name under the robot root."""
        direct = f"{self._robot_prim_path}/{body_name}"
        if self._stage.GetPrimAtPath(direct):
            return direct
        for prim in self._stage.Traverse():
            if (
                prim.GetName() == body_name
                and prim.GetPath().pathString.startswith(f"{self._robot_prim_path}/")
            ):
                return prim.GetPath().pathString
        return ""

    def _write_joint_positions_to_usd(self, joint_positions: np.ndarray):
        """Write joint drive target positions to USD joint prims.

        This ensures the next Press-Play starts from the jogged configuration.
        """
        if joint_positions is None:
            return

        articulation_view = getattr(self._robot, "_articulation_view", None)
        if articulation_view is None:
            return
        joint_names = list(getattr(articulation_view, "joint_names", []))

        i = 0
        for prim in self._stage.Traverse():
            if i >= len(joint_positions):
                break
            prim_path = prim.GetPath().pathString
            if not prim_path.startswith(f"{self._robot_prim_path}/"):
                continue
            type_name = prim.GetTypeName()
            if type_name not in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint",
                                  "RevoluteJoint", "PrismaticJoint"):
                continue
            joint_name = prim.GetName()
            # Match by position in joint_names list if possible
            if joint_names:
                try:
                    idx = joint_names.index(joint_name)
                    pos_val = float(joint_positions[idx])
                except (ValueError, IndexError):
                    pos_val = float(joint_positions[i])
            else:
                pos_val = float(joint_positions[i])

            is_revolute = type_name in ("PhysicsRevoluteJoint", "RevoluteJoint")
            drive_ns = "drive:angular:physics" if is_revolute else "drive:linear:physics"
            target_attr_name = f"{drive_ns}:targetPosition"
            state_pos_attr_name = (
                "state:angular:physics:position" if is_revolute else "state:linear:physics:position"
            )
            state_vel_attr_name = (
                "state:angular:physics:velocity" if is_revolute else "state:linear:physics:velocity"
            )
            attr = prim.GetAttribute(target_attr_name)
            value = float(np.degrees(pos_val)) if is_revolute else pos_val
            if attr:
                attr.Set(value)
            state_attr = prim.GetAttribute(state_pos_attr_name)
            if state_attr:
                state_attr.Set(value)
            vel_attr = prim.GetAttribute(state_vel_attr_name)
            if vel_attr:
                vel_attr.Set(0.0)
            i += 1

    def _apply_joint_positions(self, joint_positions: np.ndarray):
        """Apply joint positions, teleporting in kinematic mode and driving in sim mode."""
        if joint_positions is None:
            return
        joint_positions = np.array(joint_positions, dtype=float)
        if self._kinematic_mode:
            self._robot.set_joint_positions(joint_positions)
            self._zero_joint_velocities(len(joint_positions))
            self._sync_kinematic_transforms()
            return
        self._robot.apply_action(ArticulationAction(joint_positions=joint_positions))

    def _apply_articulation_action(self, action: ArticulationAction):
        if action is None:
            return
        joint_positions = getattr(action, "joint_positions", None)
        if self._kinematic_mode and joint_positions is not None:
            joint_positions = np.array(joint_positions, dtype=float)
            self._robot.set_joint_positions(joint_positions)
            self._zero_joint_velocities(len(joint_positions))
            self._sync_kinematic_transforms()
            return
        self._robot.apply_action(action)

    def _zero_joint_velocities(self, joint_count: int):
        try:
            self._robot.set_joint_velocities(np.zeros(joint_count, dtype=float))
        except Exception:
            pass

    def _update_articulations_kinematic(self):
        sim_view = self._physx_sim_view
        if sim_view is None:
            return
        try:
            sim_view.update_articulations_kinematic()
        except Exception as exc:
            carb.log_warn(f"Jogger: failed to update kinematic articulation links ({exc})")

    def set_ball_size(self, size: float):
        self._ball_size = float(size)
        if self._ball_prim:
            self._recreate_ball_preserving_pose()

    def set_ball_shape(self, shape: str):
        shape = self._sanitize_ball_shape(shape)
        if shape == self._ball_shape:
            return
        self._ball_shape = shape
        if self._ball_prim:
            self._apply_ball_shape()

    def set_ball_transparency(self, transparency: float):
        self._ball_transparency = float(np.clip(transparency, _MIN_BALL_TRANSPARENCY, _MAX_BALL_TRANSPARENCY))
        if self._ball_prim:
            self._apply_ball_opacity(self._ball_opacity())

    def set_ball_color(self, color):
        self._ball_color = self._sanitize_ball_color(color)
        if self._ball_prim:
            self._apply_ball_color()

    def _sanitize_ball_color(self, color):
        if color is None:
            color = _DEFAULT_BALL_COLOR
        return tuple(float(value) for value in np.clip(np.array(color[:3], dtype=float), 0.0, 1.0))

    def _sanitize_ball_shape(self, shape: str):
        shape = str(shape or _DEFAULT_BALL_SHAPE).strip().lower()
        return shape if shape in _BALL_SHAPES else _DEFAULT_BALL_SHAPE

    def _recreate_ball_preserving_pose(self):
        position, orientation = self._get_ball_pose()
        if position is None and self._target_position is not None:
            position = self._target_position.copy()
        if orientation is None and self._target_orientation is not None:
            orientation = self._target_orientation.copy()

        self._create_ball()
        if position is not None and orientation is not None:
            self._move_ball(position, orientation)

    def _ball_opacity(self):
        transparency = float(np.clip(self._ball_transparency, _MIN_BALL_TRANSPARENCY, _MAX_BALL_TRANSPARENCY))
        return 1.0 - transparency

    def _create_ball_visual(self, prim_path: str, shape: str = None):
        shape = self._sanitize_ball_shape(shape or self._ball_shape)
        size = float(self._ball_size)
        if shape == "cube":
            cube = UsdGeom.Cube.Define(self._stage, prim_path)
            cube.CreateSizeAttr(size * 1.6)
            return cube.GetPrim()

        if shape == "cone":
            cone = UsdGeom.Cone.Define(self._stage, prim_path)
            cone.CreateRadiusAttr(size)
            cone.CreateHeightAttr(size * 1.8)
            return cone.GetPrim()

        if shape == "disc":
            disc = UsdGeom.Cylinder.Define(self._stage, prim_path)
            disc.CreateRadiusAttr(size)
            disc.CreateHeightAttr(max(size * 0.12, 0.003))
            return disc.GetPrim()

        if shape == "flat_arrow":
            arrow = UsdGeom.Mesh.Define(self._stage, prim_path)
            arrow.CreatePointsAttr(
                [
                    Gf.Vec3f(0.0, 0.0, size * 1.35),
                    Gf.Vec3f(size * 0.75, 0.0, -size * 0.85),
                    Gf.Vec3f(-size * 0.75, 0.0, -size * 0.85),
                ]
            )
            arrow.CreateFaceVertexCountsAttr([3])
            arrow.CreateFaceVertexIndicesAttr([0, 1, 2])
            arrow.CreateDoubleSidedAttr(True)
            return arrow.GetPrim()

        sphere = UsdGeom.Sphere.Define(self._stage, prim_path)
        sphere.CreateRadiusAttr(size)
        return sphere.GetPrim()

    def _set_prim_display_color(self, prim, color):
        gprim = UsdGeom.Gprim(prim)
        attr = gprim.GetDisplayColorAttr()
        if not attr:
            attr = gprim.CreateDisplayColorAttr()
        attr.Set([color])

    def _set_prim_visibility(self, prim, visible: bool):
        imageable = UsdGeom.Imageable(prim)
        imageable.GetVisibilityAttr().Set(
            UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible
        )

    def _set_prim_display_opacity(self, prim, opacity: float):
        attr = prim.GetAttribute("primvars:displayOpacity")
        if not attr:
            attr = prim.CreateAttribute("primvars:displayOpacity", Sdf.ValueTypeNames.FloatArray)
        attr.Set([float(np.clip(opacity, 0.05, 1.0))])

    def _create_preview_material(self, name: str, color, opacity: float, track_color: bool = False):
        material_path = f"{self._ball_material_root_path}/{name}"
        shader_path = f"{material_path}/shader"
        material = UsdShade.Material.Define(self._stage, material_path)
        shader = UsdShade.Shader.Define(self._stage, shader_path)
        shader.CreateIdAttr("UsdPreviewSurface")
        color_input = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Float3)
        color_input.Set(Gf.Vec3f(*color))
        if track_color:
            self._ball_color_inputs.append(color_input)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35)
        opacity_input = shader.CreateInput("opacity", Sdf.ValueTypeNames.Float)
        opacity_input.Set(float(np.clip(opacity, 0.05, 1.0)))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        self._ball_opacity_inputs.append(opacity_input)
        return material

    def _bind_preview_material(self, prim, material):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            material,
            UsdShade.Tokens.weakerThanDescendants,
        )

    def _apply_ball_opacity(self, opacity: float):
        opacity = float(np.clip(opacity, 0.05, 1.0))
        for opacity_input in self._ball_opacity_inputs:
            opacity_input.Set(opacity)

        if self._ball_prim:
            for prim in Usd.PrimRange(self._ball_prim):
                if prim.IsA(UsdGeom.Gprim):
                    self._set_prim_display_opacity(prim, opacity)

    def _apply_ball_color(self):
        for color_input in self._ball_color_inputs:
            color_input.Set(Gf.Vec3f(*self._ball_color))
        for visual_prim in self._ball_visual_prims.values():
            self._set_prim_display_color(visual_prim, self._ball_color)

    def _apply_ball_shape(self):
        for shape, visual_prim in self._ball_visual_prims.items():
            self._set_prim_visibility(visual_prim, shape == self._ball_shape)

    def _configure_solver(self):
        self._joint_lower_limits = None
        self._joint_upper_limits = None
        self._ee_body_name = None
        self._ee_pose_path = None
        self._ee_body_to_tool_pos = None
        self._ee_body_to_tool_quat = None
        self._ee_jacobian_index = None
        self._use_sim_jacobian = False
        self._lula_solver = None
        self._lula_frame_name = None
        self._lula_enabled = False
        self._clear_lula_hold_action()
        self._lula_settle_pending = False
        self._lula_time_since_attempt = 0.0
        self._lula_retarget_time_since_attempt = _GLOBAL_IK_RETRY_INTERVAL

        dof_props = getattr(self._robot, "dof_properties", None)
        if dof_props is not None and getattr(dof_props, "dtype", None) is not None:
            if "hasLimits" in dof_props.dtype.names:
                has_limits = dof_props["hasLimits"].astype(bool)
                lower = dof_props["lower"].astype(float)
                upper = dof_props["upper"].astype(float)
                self._joint_lower_limits = np.where(has_limits, lower, -np.inf)
                self._joint_upper_limits = np.where(has_limits, upper, np.inf)

        articulation_view = getattr(self._robot, "_articulation_view", None)
        if articulation_view is None or not hasattr(articulation_view, "get_jacobians"):
            carb.log_warn("Falling back to numerical Jacobian: articulation view has no Jacobians")
            self._configure_lula_solver()
            return

        body_names = list(getattr(articulation_view, "body_names", []))
        if not body_names:
            carb.log_warn("Falling back to numerical Jacobian: articulation body names unavailable")
            self._configure_lula_solver()
            return

        ee_body_name = self._resolve_end_effector_body_name(body_names)
        if ee_body_name is None:
            carb.log_warn(
                f"Falling back to numerical Jacobian: could not resolve end effector body from '{self._end_effector_path}'"
            )
            self._configure_lula_solver()
            return

        body_index = articulation_view.get_body_index(ee_body_name)
        jacobian_shape = articulation_view.get_jacobian_shape()
        jacobian_body_count = jacobian_shape[0] if jacobian_shape else 0
        jacobian_index = body_index - 1
        if jacobian_index < 0 or jacobian_index >= jacobian_body_count:
            carb.log_warn(
                f"Falling back to numerical Jacobian: body '{ee_body_name}' has invalid Jacobian index {jacobian_index}"
            )
            self._configure_lula_solver()
            return

        self._ee_body_name = ee_body_name
        self._ee_pose_path = self._resolve_end_effector_pose_path(ee_body_name)
        self._ee_jacobian_index = jacobian_index
        self._use_sim_jacobian = True
        carb.log_info(
            f"Using articulation Jacobian for end effector body: {ee_body_name} (pose path: {self._ee_pose_path})"
        )
        self._configure_lula_solver()

    def _configure_lula_solver(self):
        if self._kinematic_mode:
            carb.log_info("Lula settle disabled in kinematic mode; using articulation Jacobian directly")
            return

        try:
            from omni.isaac.motion_generation import ArticulationKinematicsSolver, LulaKinematicsSolver
            from omni.isaac.motion_generation.interface_config_loader import (
                load_supported_lula_kinematics_solver_config,
            )
        except ImportError:
            try:
                from isaacsim.robot_motion.motion_generation import ArticulationKinematicsSolver, LulaKinematicsSolver
                from isaacsim.robot_motion.motion_generation.interface_config_loader import (
                    load_supported_lula_kinematics_solver_config,
                )
            except Exception as exc:
                carb.log_warn(f"Lula settle disabled: failed to import motion generation APIs ({exc})")
                return

        robot_name = self._infer_supported_robot_name()
        if robot_name is None:
            carb.log_info(
                f"Lula settle disabled: no supported config mapping for robot '{self._robot_prim_path}'"
            )
            return

        solver_config = load_supported_lula_kinematics_solver_config(robot_name)
        if not solver_config:
            carb.log_warn(f"Lula settle disabled: no supported kinematics config for '{robot_name}'")
            return

        try:
            kinematics_solver = LulaKinematicsSolver(**solver_config)
            frame_name = self._resolve_lula_end_effector_frame(kinematics_solver.get_all_frame_names())
            if frame_name is None:
                carb.log_warn(
                    f"Lula settle disabled: could not map end effector path '{self._end_effector_path}' "
                    f"to a Lula frame for '{robot_name}'"
                )
                return

            self._lula_solver = ArticulationKinematicsSolver(self._robot, kinematics_solver, frame_name)
            self._lula_frame_name = frame_name
            self._lula_enabled = True
            carb.log_info(f"Using Lula settle IK for '{robot_name}' frame '{frame_name}'")
        except Exception as exc:
            carb.log_warn(f"Lula settle disabled: failed to initialize solver ({exc})")

    def _infer_supported_robot_name(self):
        robot_name = self._robot_prim_path.rsplit("/", 1)[-1].lower()
        aliases = (
            ("ur16e", "UR16e"),
            ("ur10e", "UR10e"),
            ("ur10", "UR10"),
            ("ur5e", "UR5e"),
            ("ur5", "UR5"),
            ("ur3e", "UR3e"),
            ("ur3", "UR3"),
            ("fr3", "FR3"),
            ("franka", "Franka"),
            ("panda", "Franka"),
        )
        for needle, supported_name in aliases:
            if needle in robot_name:
                return supported_name
        return None

    def _resolve_lula_end_effector_frame(self, frame_names):
        frame_names = list(frame_names or [])
        if not frame_names:
            return None

        candidates = []
        prim_path = self._end_effector_path or self._ee_pose_path
        if prim_path:
            prim = self._stage.GetPrimAtPath(prim_path)
            robot_root = self._stage.GetPrimAtPath(self._robot_prim_path)
            robot_root_path = robot_root.GetPath() if robot_root and robot_root.IsValid() else None
            while prim and prim.IsValid():
                candidates.append(prim.GetName())
                if robot_root_path is not None and prim.GetPath() == robot_root_path:
                    break
                prim = prim.GetParent()

        if self._ee_body_name:
            candidates.append(self._ee_body_name)

        candidates.extend(("tool0", "flange", "ee_link", "wrist_3_link"))
        seen = set()
        for name in candidates:
            if not name or name in seen:
                continue
            seen.add(name)
            if name in frame_names:
                return name

        return frame_names[-1]

    def _mark_target_dirty(self):
        self._holding_setpoint = False
        self._hold_requires_orientation = True
        self._stable_target_time = 0.0
        self._clear_lula_hold_action()
        self._lula_settle_pending = True
        self._lula_time_since_attempt = 0.0
        self._lula_retarget_time_since_attempt = _GLOBAL_IK_RETRY_INTERVAL

    def _clear_lula_hold_action(self):
        self._lula_hold_action = None
        self._lula_hold_kind = None
        self._lula_hold_uses_orientation = False

    def _should_use_global_ik(self, pos_error_norm: float, rot_error_norm: float) -> bool:
        return (
            pos_error_norm >= _GLOBAL_IK_POS_TRIGGER
            or rot_error_norm >= _GLOBAL_IK_ROT_TRIGGER
        )

    def _can_release_global_ik(self, pos_error_norm: float, rot_error_norm: float) -> bool:
        if pos_error_norm > _GLOBAL_IK_POS_RELEASE:
            return False
        if self._lula_hold_uses_orientation and rot_error_norm > _GLOBAL_IK_ROT_RELEASE:
            return False
        return True

    def _resolve_end_effector_body_name(self, body_names):
        if self._end_effector_path:
            prim = self._stage.GetPrimAtPath(self._end_effector_path)
            while prim and prim.IsValid():
                name = prim.GetName()
                if name in body_names:
                    return name
                prim = prim.GetParent()
        return body_names[-1] if body_names else None

    def _resolve_end_effector_pose_path(self, ee_body_name: str):
        body_path = f"{self._robot_prim_path}/{ee_body_name}"
        body_prim = self._stage.GetPrimAtPath(body_path)
        if not body_prim or not body_prim.IsValid():
            body_prim = None
            for prim in self._stage.Traverse():
                if prim.GetName() == ee_body_name and prim.GetPath().pathString.startswith(
                    f"{self._robot_prim_path}/"
                ):
                    body_prim = prim
                    body_path = prim.GetPath().pathString
                    break

        if not self._end_effector_path:
            return body_path if body_prim else ""

        ee_prim = self._stage.GetPrimAtPath(self._end_effector_path)
        if not ee_prim or not ee_prim.IsValid():
            return body_path if body_prim else ""

        prim = ee_prim
        while prim and prim.IsValid():
            if body_prim and prim.GetPath() == body_prim.GetPath():
                return self._end_effector_path
            prim = prim.GetParent()

        if body_prim:
            self._ee_body_to_tool_pos = np.zeros(3, dtype=float)
            self._ee_body_to_tool_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        carb.log_info(
            f"End effector path '{self._end_effector_path}' is not attached to articulation body '{ee_body_name}'. "
            f"Using articulation body '{body_path}' as the live jogging frame."
        )
        return body_path if body_prim else self._end_effector_path

    def _get_end_effector_body_pose(self):
        if not self._ee_body_name:
            return None, None, None
        body_path = self._find_body_prim_path(self._ee_body_name)
        if not body_path:
            body_path = f"{self._robot_prim_path}/{self._ee_body_name}"
        return self._get_prim_world_transform(body_path)

    def _get_task_jacobian(self):
        if not self._use_sim_jacobian or self._ee_jacobian_index is None:
            return self._jacobian

        try:
            jacobians = self._robot._articulation_view.get_jacobians()
        except Exception as exc:
            carb.log_warn(f"Falling back to cached Jacobian: {exc}")
            self._use_sim_jacobian = False
            return self._jacobian

        if jacobians is None or len(jacobians) == 0:
            return self._jacobian

        # Isaac returns [articulation, body_without_root, spatial_row, dof].
        # Rows 0:3 are translational velocity, rows 3:6 angular velocity.
        J = np.array(jacobians[0, self._ee_jacobian_index, 0:6, :], dtype=float)

        ee_pos, _, _ = self._get_end_effector_transform()
        body_pos, _, _ = self._get_end_effector_body_pose()
        if ee_pos is not None and body_pos is not None:
            offset = ee_pos - body_pos
            if np.linalg.norm(offset) > 1e-6:
                J = J.copy()
                J[0:3, :] = J[0:3, :] - (_skew(offset) @ J[3:6, :])

        return J

    def _get_ball_pose(self):
        """Read the ball world-space pose from the live USD stage."""
        import omni.usd
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            return None, None
        prim = stage.GetPrimAtPath(self._ball_path)
        if not prim or not prim.IsValid():
            return None, None

        visual_prim = self._ball_visual_prims.get(self._ball_shape)
        if visual_prim and visual_prim.IsValid():
            visual_xform = UsdGeom.Xformable(visual_prim)
            if visual_xform.GetOrderedXformOps():
                position, orientation = self._get_pose_from_prim(visual_prim)
                if position is not None and orientation is not None:
                    visual_xform.ClearXformOpOrder()
                    self._move_ball(position, orientation)
                    return position, orientation

        return self._get_pose_from_prim(prim)

    def _get_pose_from_prim(self, prim):
        transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
        translation = transform.ExtractTranslation()
        quat = rot_matrices_to_quats(np.array([transform.ExtractRotationMatrix()]))[0]
        position = np.array([translation[0], translation[1], translation[2]], dtype=float)
        return position, _normalize_quat(quat)

    def _move_ball(self, position: np.ndarray, orientation: np.ndarray):
        """Set ball world-space position, fetching the attribute fresh from the
        live stage to avoid holding a stale Python reference across resets."""
        import omni.usd
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            return
        prim = stage.GetPrimAtPath(self._ball_path)
        if not prim or not prim.IsValid():
            return
        attr = prim.GetAttribute("xformOp:translate")
        if attr:
            attr.Set(Gf.Vec3d(float(position[0]), float(position[1]), float(position[2])))
        orient_attr = prim.GetAttribute("xformOp:orient")
        if orient_attr:
            orient_attr.Set(_np_quat_to_gf(orientation))

    def _get_prim_world_transform(self, prim_path: str):
        prim = get_prim_at_path(prim_path)
        if not prim:
            return None, None, None
        xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
        translation = xf.ExtractTranslation()
        quat = rot_matrices_to_quats(np.array([xf.ExtractRotationMatrix()]))[0]
        euler = quat_to_euler_angles(quat) * 180.0 / np.pi
        position = np.array([translation[0], translation[1], translation[2]], dtype=float)
        return position, _normalize_quat(quat), euler

    def _get_robot_root_world_pose(self):
        if not self._robot or not self._robot.handles_initialized:
            return None, None
        try:
            positions, orientations = self._robot._articulation_view.get_world_poses()
            if positions is None or orientations is None:
                return None, None
            return np.array(positions[0], dtype=float), _normalize_quat(np.array(orientations[0], dtype=float))
        except Exception:
            return None, None

    def _world_to_solver_pose(self, position: np.ndarray, orientation: np.ndarray | None):
        root_pos, root_quat = self._get_robot_root_world_pose()
        if root_pos is None or root_quat is None:
            return position, orientation

        root_rot = _quat_to_rot_matrix(root_quat)
        local_pos = root_rot.T @ (np.array(position, dtype=float) - root_pos)

        if orientation is None:
            return local_pos, None

        local_quat = _quat_multiply(_quat_conjugate(root_quat), _normalize_quat(orientation))
        return local_pos, _normalize_quat(local_quat)

    def _solver_to_world_pose(self, position: np.ndarray, rotation_matrix: np.ndarray):
        root_pos, root_quat = self._get_robot_root_world_pose()
        if root_pos is None or root_quat is None:
            quat = rot_matrices_to_quats(np.array([rotation_matrix]))[0]
            euler = quat_to_euler_angles(quat) * 180.0 / np.pi
            return np.array(position, dtype=float), _normalize_quat(quat), euler

        root_rot = _quat_to_rot_matrix(root_quat)
        world_pos = root_pos + (root_rot @ np.array(position, dtype=float))
        world_rot = root_rot @ np.array(rotation_matrix, dtype=float)
        quat = rot_matrices_to_quats(np.array([world_rot]))[0]
        euler = quat_to_euler_angles(quat) * 180.0 / np.pi
        return world_pos, _normalize_quat(quat), euler

    # ------------------------------------------------------------------
    # End-effector pose
    # ------------------------------------------------------------------

    def _get_end_effector_transform(self):
        if not self._robot or not self._robot.handles_initialized:
            return None, None, None
        try:
            if self._ee_body_to_tool_pos is not None and self._ee_body_to_tool_quat is not None:
                body_pos, body_quat, _ = self._get_end_effector_body_pose()
                if body_pos is not None and body_quat is not None:
                    body_rot = _quat_to_rot_matrix(body_quat)
                    position = body_pos + (body_rot @ self._ee_body_to_tool_pos)
                    orientation = _quat_multiply(body_quat, self._ee_body_to_tool_quat)
                    euler = quat_to_euler_angles(orientation) * 180.0 / np.pi
                    return position, _normalize_quat(orientation), euler

            ee_path = self._ee_pose_path or self._end_effector_path
            if ee_path:
                pose = self._get_prim_world_transform(ee_path)
                if pose[0] is not None and pose[1] is not None:
                    return pose
            if self._lula_enabled and self._lula_solver is not None:
                local_pos, local_rot = self._lula_solver.compute_end_effector_pose()
                return self._solver_to_world_pose(local_pos, local_rot)
        except Exception as e:
            carb.log_warn(f"Error getting end effector transform: {e}")
        return None, None, None

    def get_end_effector_pose(self):
        """Return (position_np3, euler_deg_np3) in world space, or (None, None)."""
        position, _, euler = self._get_end_effector_transform()
        return position, euler

    # ------------------------------------------------------------------
    # Per-step update (called from physics callback)
    # ------------------------------------------------------------------

    def update(self, dt: float, ik_damping: float = 0.05, smoothing: float = 0.8):
        try:
            self._update_ik(dt, ik_damping, smoothing)
        finally:
            if self._kinematic_mode and self._physx_started_by_us:
                self._advance_physx(dt)

    def _update_ik(self, dt: float, ik_damping: float, smoothing: float):
        if not self._enabled:
            return

        # Kinematic mode: robot init was deferred from enable() because the
        # PhysX tensor API is not ready until after at least one full app-update
        # cycle following start_simulation().  Retry here on each frame.
        if self._deferred_kinematic_init:
            _MAX_DEFERRED_FRAMES = 60  # give up after ~1 s at 60 fps
            self._deferred_kinematic_init_frames += 1
            try:
                self._ensure_robot_initialized()
                self._configure_solver()
                current_joints = self._robot.get_joint_positions()
                if current_joints is not None:
                    self._robot.set_joint_positions(current_joints)
                    self._zero_joint_velocities(len(current_joints))
                self._sync_kinematic_transforms()
                # Kinematic enable always starts from the current FK pose. This
                # avoids chasing a stale marker from the previous jog session.
                ee_pos, ee_quat, _ = self._get_end_effector_transform()
                if ee_pos is not None and ee_quat is not None:
                    self._target_position = ee_pos.copy()
                    self._target_orientation = ee_quat.copy()

                if self._target_position is not None and self._target_orientation is not None:
                    self._filtered_target_position = self._target_position.copy()
                    self._filtered_target_orientation = self._target_orientation.copy()
                    self._move_ball(self._target_position, self._target_orientation)
                    self._ball_sync_pending = False
                    self._holding_setpoint = False
                    self._hold_requires_orientation = True
                    self._mark_target_dirty()
                # Reset IK / calibration state now that solver is configured
                self._state             = self._STATE_READY if self._use_sim_jacobian else self._STATE_CALIBRATING
                self._jacobian          = None
                self._prev_joints       = None
                self._prev_ee_pos       = None
                self._calib_probe       = 0
                self._calib_reading     = False
                self._calib_base_joints = None
                self._calib_base_ee     = None
                self._calib_base_ee_quat = None
                self._calib_jacobian    = None
                self._deferred_kinematic_init = False
                carb.log_info("Jogger: kinematic init complete after "
                              f"{self._deferred_kinematic_init_frames} frame(s)")
            except Exception as exc:
                if self._deferred_kinematic_init_frames >= _MAX_DEFERRED_FRAMES:
                    carb.log_error(
                        f"Jogger: kinematic init failed after {_MAX_DEFERRED_FRAMES} frames: {exc}"
                    )
                    self._deferred_kinematic_init = False
                    self.disable()
                else:
                    carb.log_info(f"Jogger: kinematic init pending (frame "
                                  f"{self._deferred_kinematic_init_frames}): {exc}")
            return  # Either way, skip IK this frame

        if not self._robot or not self._robot.handles_initialized:
            return
        if self._target_position is None or self._target_orientation is None:
            return

        target_changed = False
        if self._ball_sync_pending:
            self._move_ball(self._target_position, self._target_orientation)
            self._ball_sync_pending = False
        else:
            ball_position, ball_orientation = self._get_ball_pose()
            if ball_position is not None and not np.allclose(ball_position, self._target_position, atol=1e-5):
                self._target_position = ball_position
                target_changed = True
            if ball_orientation is not None and _quat_distance(ball_orientation, self._target_orientation) > 1e-4:
                self._target_orientation = ball_orientation
                target_changed = True

        if target_changed:
            self._mark_target_dirty()

        step_dt = max(float(dt), 0.0)
        self._lula_retarget_time_since_attempt += step_dt
        if not target_changed:
            self._stable_target_time += step_dt
            self._lula_time_since_attempt += step_dt

        if self._filtered_target_position is None:
            self._filtered_target_position = self._target_position.copy()
        else:
            blend = float(np.clip(1.0 - smoothing, 0.05, 1.0))
            self._filtered_target_position += blend * (
                self._target_position - self._filtered_target_position
            )
        if self._filtered_target_orientation is None:
            self._filtered_target_orientation = self._target_orientation.copy()
        else:
            blend = float(np.clip(1.0 - smoothing, 0.05, 1.0))
            self._filtered_target_orientation = _quat_slerp(
                self._filtered_target_orientation,
                self._target_orientation,
                blend,
            )

        if self._state == self._STATE_CALIBRATING:
            self._calibration_step()
        else:
            current_ee_pos, current_ee_quat, _ = self._get_end_effector_transform()
            if current_ee_pos is None or current_ee_quat is None:
                return

            raw_pos_error_norm = np.linalg.norm(self._target_position - current_ee_pos)
            raw_rot_error_norm = np.linalg.norm(
                _orientation_error(current_ee_quat, self._target_orientation)
            )

            if self._lula_enabled and self._should_use_global_ik(raw_pos_error_norm, raw_rot_error_norm):
                if self._lula_hold_action is not None and self._lula_hold_kind == "retarget":
                    if self._can_release_global_ik(raw_pos_error_norm, raw_rot_error_norm):
                        self._clear_lula_hold_action()
                    else:
                        if self._lula_retarget_time_since_attempt >= _GLOBAL_IK_RETRY_INTERVAL:
                            self._attempt_lula_retarget(self._target_position, self._target_orientation)
                        if self._lula_hold_action is not None:
                            self._apply_articulation_action(self._lula_hold_action)
                        return

                if self._lula_hold_action is None and self._lula_retarget_time_since_attempt >= _GLOBAL_IK_RETRY_INTERVAL:
                    if self._attempt_lula_retarget(self._target_position, self._target_orientation):
                        self._apply_articulation_action(self._lula_hold_action)
                    return

            if self._lula_enabled and not self._is_dragging and self._stable_target_time >= _LULA_SETTLE_DELAY:
                if self._lula_hold_action is None and (
                    self._lula_settle_pending or self._lula_time_since_attempt >= _LULA_RETRY_INTERVAL
                ):
                    if self._holding_setpoint:
                        # DLS IK already converged within tolerance — skip Lula.
                        # Lula's analytic solver may return a different kinematic
                        # configuration (UR has up to 8 IK solutions) even for the
                        # same target, which would move the robot away from its
                        # current pose unnecessarily.
                        self._lula_settle_pending = False
                        self._lula_time_since_attempt = 0.0
                    else:
                        self._attempt_lula_settle(
                            self._filtered_target_position,
                            self._filtered_target_orientation,
                        )

                if self._lula_hold_action is not None:
                    self._apply_articulation_action(self._lula_hold_action)
                    return

                # Once the target is stationary, stop nudging with the Jacobian
                # loop and wait for the next Lula attempt or user interaction.
                return

            self._apply_ik(
                self._filtered_target_position,
                self._filtered_target_orientation,
                ik_damping,
            )

    # ------------------------------------------------------------------
    # Jacobian calibration  (2 physics steps per joint)
    # ------------------------------------------------------------------

    def _calibration_step(self):
        """Probe each joint one at a time to build the numerical Jacobian.

        Two physics steps per joint:
          step A — set perturbed joints  (physics will propagate, USD updates)
          step B — read new EE position  (USD now reflects step-A perturbation)
        """
        joints = self._robot.get_joint_positions()
        if joints is None:
            return
        n = len(joints)

        # First call: capture base state
        if self._calib_base_joints is None:
            self._calib_base_joints = joints.copy()
            self._calib_base_ee, self._calib_base_ee_quat, _ = self._get_end_effector_transform()
            self._calib_jacobian   = np.zeros((6, n))
            self._calib_probe      = 0
            self._calib_reading    = False
            return

        # All joints probed → adopt Jacobian and switch to ready
        if self._calib_probe >= n:
            self._apply_joint_positions(self._calib_base_joints)
            self._jacobian          = self._calib_jacobian
            self._calib_base_joints = None
            self._state             = self._STATE_READY
            carb.log_info(f"Jacobian calibrated ({n} joints) — ready to jog")
            return

        if not self._calib_reading:
            # Step A: apply perturbation.
            # Set BOTH positions and drive targets so the drive doesn't fight
            # the perturbation back within the same step.
            perturbed = self._calib_base_joints.copy()
            perturbed[self._calib_probe] += _CALIB_DELTA
            self._apply_joint_positions(perturbed)
            self._calib_reading = True
        else:
            # Step B: USD has been updated by last step's perturbed joints
            new_ee, new_quat, _ = self._get_end_effector_transform()
            if new_ee is not None and self._calib_base_ee is not None:
                self._calib_jacobian[0:3, self._calib_probe] = (
                    new_ee - self._calib_base_ee
                ) / _CALIB_DELTA
            if new_quat is not None and self._calib_base_ee_quat is not None:
                self._calib_jacobian[3:6, self._calib_probe] = (
                    _orientation_error(self._calib_base_ee_quat, new_quat) / _CALIB_DELTA
                )
            # Restore base joints and advance to next probe
            self._apply_joint_positions(self._calib_base_joints)
            self._calib_reading = False
            self._calib_probe  += 1

    # ------------------------------------------------------------------
    # IK  (Damped Least Squares + Broyden online update)
    # ------------------------------------------------------------------

    def _attempt_lula_settle(self, target_pos: np.ndarray, target_quat: np.ndarray):
        if not self._lula_enabled or self._lula_solver is None:
            return False

        self._lula_settle_pending = False
        self._lula_time_since_attempt = 0.0

        attempts = (
            (target_quat, "pose"),
            (None, "position-only"),
        )
        for orientation, mode in attempts:
            solver_target_pos, solver_target_orientation = self._world_to_solver_pose(target_pos, orientation)
            try:
                action, success = self._lula_solver.compute_inverse_kinematics(
                    target_position=solver_target_pos,
                    target_orientation=solver_target_orientation,
                    position_tolerance=_MIN_ERROR,
                    orientation_tolerance=_MIN_ROT_ERROR if solver_target_orientation is not None else None,
                )
            except Exception as exc:
                carb.log_warn(f"Lula settle {mode} solve failed with an exception: {exc}")
                continue

            if success and action is not None:
                self._lula_hold_action = action
                self._lula_hold_kind = "settle"
                self._lula_hold_uses_orientation = orientation is not None
                carb.log_info(
                    f"Lula settle locked target using {mode} IK on frame '{self._lula_frame_name}'"
                )
                return True

        carb.log_warn(
            f"Lula settle could not find a solution for frame '{self._lula_frame_name}'. "
            "Holding the previous drive target until the target changes."
        )
        return False

    def _attempt_lula_retarget(self, target_pos: np.ndarray, target_quat: np.ndarray):
        if not self._lula_enabled or self._lula_solver is None:
            return False

        self._lula_retarget_time_since_attempt = 0.0

        attempts = (
            (target_quat, "pose"),
            (None, "position-only"),
        )
        for orientation, mode in attempts:
            solver_target_pos, solver_target_orientation = self._world_to_solver_pose(target_pos, orientation)
            try:
                action, success = self._lula_solver.compute_inverse_kinematics(
                    target_position=solver_target_pos,
                    target_orientation=solver_target_orientation,
                    position_tolerance=_GLOBAL_IK_POS_RELEASE,
                    orientation_tolerance=_GLOBAL_IK_ROT_RELEASE if solver_target_orientation is not None else None,
                )
            except Exception as exc:
                carb.log_warn(f"Lula retarget {mode} solve failed with an exception: {exc}")
                continue

            if success and action is not None:
                self._lula_hold_action = action
                self._lula_hold_kind = "retarget"
                self._lula_hold_uses_orientation = orientation is not None
                carb.log_info(
                    f"Lula retarget engaged using {mode} IK on frame '{self._lula_frame_name}'"
                )
                return True

        carb.log_warn(
            f"Lula retarget could not find a solution for frame '{self._lula_frame_name}'. "
            "Holding the previous drive target instead of chasing the goal with local Jacobian steps."
        )
        return False

    def _apply_ik(self, target_pos: np.ndarray, target_quat: np.ndarray, damping: float):
        current_joints = self._robot.get_joint_positions()
        joint_velocities = self._robot.get_joint_velocities()
        current_ee_pos, current_ee_quat, _ = self._get_end_effector_transform()
        if current_joints is None or current_ee_pos is None or current_ee_quat is None:
            return

        pos_error = target_pos - current_ee_pos
        rot_error = _orientation_error(current_ee_quat, target_quat)
        pos_error_norm = np.linalg.norm(pos_error)
        rot_error_norm = np.linalg.norm(rot_error)
        joint_vel_norm = 0.0 if joint_velocities is None else float(np.linalg.norm(joint_velocities))

        if self._holding_setpoint:
            if pos_error_norm < _WAKE_POS_ERROR and (
                not self._hold_requires_orientation or rot_error_norm < _WAKE_ROT_ERROR
            ):
                return
            self._holding_setpoint = False
            self._hold_requires_orientation = True

        if pos_error_norm < _MIN_ERROR and rot_error_norm < _MIN_ROT_ERROR:
            self._apply_joint_positions(current_joints)
            self._holding_setpoint = True
            self._hold_requires_orientation = True
            return

        if (
            pos_error_norm < _SETTLE_POS_ERROR
            and rot_error_norm < _SETTLE_ROT_ERROR
            and joint_vel_norm < _SETTLE_JOINT_VEL
        ):
            self._apply_joint_positions(current_joints)
            self._holding_setpoint = True
            self._hold_requires_orientation = True
            return

        # Some articulated fingertip links can reach the requested position
        # but not preserve the stored orientation. Once the target has stopped
        # moving, prefer locking the converged position instead of hunting the
        # residual orientation indefinitely.
        if (
            not self._is_dragging
            and self._stable_target_time >= _LULA_SETTLE_DELAY
            and pos_error_norm < _SETTLE_POS_ERROR
            and joint_vel_norm < _SETTLE_JOINT_VEL
        ):
            self._apply_joint_positions(current_joints)
            self._holding_setpoint = True
            self._hold_requires_orientation = False
            return

        # Damped least squares:  dq = J^T (J J^T + λ²I)⁻¹ e
        J = self._get_task_jacobian()
        if J is None:
            return

        if rot_error_norm > _MAX_ROT_ERROR_STEP:
            rot_error *= _MAX_ROT_ERROR_STEP / rot_error_norm
            rot_error_norm = _MAX_ROT_ERROR_STEP

        # Let the arm settle on position first, then progressively blend in
        # orientation correction to avoid wrist hunting near the goal.
        rot_weight = 0.0
        if pos_error_norm <= _ROT_TASK_START_ERROR:
            rot_blend = 1.0 - (pos_error_norm / _ROT_TASK_START_ERROR)
            if rot_error_norm >= _MIN_ROT_ERROR:
                rot_weight = _ROT_GAIN * rot_blend

        task_error = np.concatenate((pos_error * _TASK_GAIN, rot_error * rot_weight))
        JJT = J @ J.T + damping ** 2 * np.eye(J.shape[0])
        dq  = J.T @ np.linalg.solve(JJT, task_error)

        dq_norm = np.linalg.norm(dq)
        if dq_norm > _MAX_STEP:
            dq *= _MAX_STEP / dq_norm

        new_joints = current_joints + dq
        if self._joint_lower_limits is not None and self._joint_upper_limits is not None:
            new_joints = np.clip(new_joints, self._joint_lower_limits, self._joint_upper_limits)

        self._prev_joints = current_joints.copy()
        self._prev_ee_pos = current_ee_pos.copy()

        self._apply_joint_positions(new_joints)

    # ------------------------------------------------------------------
    # Input callbacks
    # ------------------------------------------------------------------

    def _on_keyboard_event(self, event, *args, **kwargs):
        ctrl_keys = (
            carb.input.KeyboardInput.LEFT_CONTROL,
            carb.input.KeyboardInput.RIGHT_CONTROL,
        )
        if event.input in ctrl_keys:
            if event.type == carb.input.KeyboardEventType.KEY_PRESS:
                self._ctrl_held = True
            elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
                self._ctrl_held      = False
                self._is_dragging    = False
                self._last_mouse_pos = None
        return True

    def _on_mouse_event(self, event, *args, **kwargs):
        if not self._enabled:
            return True

        if event.type == carb.input.MouseEventType.LEFT_BUTTON_DOWN:
            if self._ctrl_held:
                self._is_dragging    = True
                self._last_mouse_pos = (
                    event.normalized_coords.x,
                    event.normalized_coords.y,
                )

        elif event.type == carb.input.MouseEventType.LEFT_BUTTON_UP:
            if self._is_dragging:
                self._is_dragging    = False
                self._last_mouse_pos = None

        elif event.type == carb.input.MouseEventType.MOVE:
            if self._is_dragging and self._last_mouse_pos is not None:
                nx = event.normalized_coords.x
                ny = event.normalized_coords.y
                dx = nx - self._last_mouse_pos[0]
                dy = ny - self._last_mouse_pos[1]
                self._last_mouse_pos = (nx, ny)
                if self._target_position is not None:
                    self._target_position = (
                        self._target_position + self._screen_delta_to_world(dx, dy)
                    )
                    self._ball_sync_pending = True
                    self._mark_target_dirty()

        return True

    def _screen_delta_to_world(self, dx: float, dy: float) -> np.ndarray:
        """Project a normalised-screen-space mouse delta into world space.

        Moves the target in the camera's right/up plane at the ball's depth,
        so the ball tracks the cursor regardless of camera angle or distance.
        """
        try:
            viewport = viewport_utils.get_active_viewport()
            if viewport is None:
                raise RuntimeError("No active viewport")

            # Row-major world→camera view matrix: row 0 = right, row 1 = up
            view = np.array(viewport.view).reshape(4, 4)
            cam_right = view[0, :3]
            cam_up    = view[1, :3]
            cam_pos   = -(view[:3, :3].T @ view[:3, 3])

            ref  = self._target_position if self._target_position is not None else np.zeros(3)
            dist = max(float(np.linalg.norm(ref - cam_pos)), 0.5)

            # proj[1,1] = 1/tan(fovy/2); normalized_coords in [0,1] so ×2 for NDC
            proj = np.array(viewport.projection).reshape(4, 4)
            inv_tan_fov = abs(float(proj[1, 1]))
            if inv_tan_fov < 1e-6:
                inv_tan_fov = 1.0
            scale = dist / inv_tan_fov

            return cam_right * (dx * 2.0 * scale) + cam_up * (-dy * 2.0 * scale)

        except Exception as e:
            carb.log_warn(f"Screen-to-world fallback ({e})")
            return np.array([dx * 2.0, -dy * 2.0, 0.0])

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def shutdown(self):
        self.disable()
        if self._ball_prim:
            delete_prim(self._ball_path)
            self._ball_prim = None
            self._ball_visual_prims = {}
        if self._stage and self._stage.GetPrimAtPath(self._ball_material_root_path):
            delete_prim(self._ball_material_root_path)
        self._ball_opacity_inputs = []
        self._ball_color_inputs = []
        self._robot = None
