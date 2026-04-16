"""
Robot Jogger Widget
Main UI and logic for interactive robot jogging — supports multiple robots.
"""

import os
import omni.ui as ui
import omni.kit.app
import omni.usd
from omni.isaac.ui.ui_utils import btn_builder, state_btn_builder
import carb
from omni.isaac.core.utils.prims import is_prim_path_valid
from pxr import Usd, UsdGeom, UsdPhysics
from .jogger_controller import JoggerController


_BALL_SHAPE_OPTIONS = (
    ("Sphere", "sphere"),
    ("Cube", "cube"),
    ("Cone", "cone"),
    ("Disc", "disc"),
    ("Flat Arrowhead", "flat_arrow"),
)

# Marker colors cycled through as new robot panels are added.
_PANEL_DEFAULT_COLORS = [
    (1.0, 0.5, 0.0),  # orange  (original default)
    (0.2, 0.6, 1.0),  # blue
    (0.3, 0.9, 0.3),  # green
    (0.9, 0.3, 0.3),  # red
    (0.8, 0.3, 0.9),  # purple
    (0.9, 0.9, 0.2),  # yellow
    (0.3, 0.9, 0.9),  # cyan
    (0.9, 0.6, 0.2),  # amber
]


# ---------------------------------------------------------------------------
# Per-robot panel
# ---------------------------------------------------------------------------

class RobotJoggerPanel:
    """Controls and JoggerController for a single robot.

    The panel does *not* build its own UI in ``__init__``; call ``_build_ui()``
    inside the desired omni.ui parent context (done by ``RobotJoggerWidget``).
    """

    def __init__(self, instance_id: str, default_robot_path: str = "/World/Robot"):
        self._instance_id = instance_id
        self._jogger_controller = None
        self._robot_prim_path = default_robot_path
        self._end_effector_path = ""
        self._end_effector_root_path = ""
        self._end_effector_options = []

        # Widget references populated by _build_ui()
        self._robot_path_field = None
        self._ee_dropdown_frame = None
        self._ee_combo = None
        self._ee_combo_model = None
        self._ball_shape_combo = None
        self._ball_shape_model = None
        self._ball_size_slider = None
        self._ball_transparency_slider = None
        self._ball_color_widget = None
        self._ball_color_model = None
        self._ik_damping_slider = None
        self._smoothing_slider = None
        self._status_label = None
        self._ee_pos_label = None
        self._ee_rot_label = None

        try:
            idx = int(instance_id) % len(_PANEL_DEFAULT_COLORS)
        except (ValueError, TypeError):
            idx = 0
        self._default_color = _PANEL_DEFAULT_COLORS[idx]

        self._jog_mode_combo = None
        self._jog_mode_model = None

        self._use_selected_robot_icon = self._get_use_selected_robot_icon()

    # ------------------------------------------------------------------
    # UI construction — called once by the container inside a frame context
    # ------------------------------------------------------------------

    def _build_ui(self):
        """Build per-robot controls into the current omni.ui parent context."""
        with ui.VStack(spacing=5, height=0):
            with ui.CollapsableFrame("Robot Setup", height=0):
                with ui.VStack(spacing=5, height=0):
                    with ui.HStack(spacing=5):
                        ui.Label("Robot Path:", width=100)
                        self._robot_path_field = ui.StringField(height=20)
                        self._robot_path_field.model.set_value(self._robot_prim_path)
                        button_kwargs = {
                            "width": 24,
                            "height": 20,
                            "clicked_fn": lambda: self._on_use_selected_robot(),
                            "tooltip": "Use selected robot",
                        }
                        if self._use_selected_robot_icon:
                            button_kwargs["image_url"] = self._use_selected_robot_icon
                        ui.Button("" if self._use_selected_robot_icon else "S", **button_kwargs)

                    with ui.HStack(spacing=5):
                        ui.Label("End Effector:", width=100)
                        self._ee_dropdown_frame = ui.Frame(height=20)
                        self._rebuild_end_effector_dropdown([], status_label="Select robot first")

                    btn_builder("", text="Load Robot", on_clicked_fn=lambda: self._on_load_robot())

            ui.Spacer(height=4)

            with ui.CollapsableFrame("Jogger Controls", height=0):
                with ui.VStack(spacing=5, height=0):
                    with ui.HStack(spacing=5):
                        state_btn_builder(
                            "Jogging",
                            a_text="Enable Jogging",
                            b_text="Disable Jogging",
                            on_clicked_fn=lambda a: self._on_toggle_jogging(a),
                        )

                    with ui.HStack(spacing=5):
                        ui.Label("Jog Mode:", width=100)
                        self._jog_mode_combo = ui.ComboBox(
                            0,
                            "Simulation (requires Play)",
                            "Kinematic (no Play needed)",
                            width=ui.Fraction(1),
                            height=20,
                            alignment=ui.Alignment.LEFT_CENTER,
                        )
                        self._jog_mode_model = self._jog_mode_combo.model

                    with ui.HStack(spacing=5):
                        ui.Label("Marker Size:", width=100)
                        self._ball_size_slider = ui.FloatSlider(min=0.01, max=0.2, height=20)
                        self._ball_size_slider.model.set_value(0.05)
                        self._ball_size_slider.model.add_value_changed_fn(
                            lambda m: self._on_ball_size_changed(m.get_value_as_float())
                        )

                    with ui.HStack(spacing=5):
                        ui.Label("Transparency:", width=100)
                        self._ball_transparency_slider = ui.FloatSlider(min=0.01, max=0.95, height=20)
                        self._ball_transparency_slider.model.set_value(0.3)
                        self._ball_transparency_slider.model.add_value_changed_fn(
                            lambda m: self._on_ball_transparency_changed(m.get_value_as_float())
                        )

                    with ui.HStack(spacing=5):
                        ui.Label("Marker Color:", width=100)
                        r, g, b = self._default_color
                        self._ball_color_widget = ui.ColorWidget(r, g, b, 1.0, height=20)
                        self._ball_color_model = self._ball_color_widget.model
                        self._ball_color_model.add_end_edit_fn(lambda *args: self._on_ball_color_changed())

                    with ui.HStack(spacing=5):
                        ui.Label("Shape:", width=100)
                        self._ball_shape_combo = ui.ComboBox(
                            0,
                            *[label for label, _ in _BALL_SHAPE_OPTIONS],
                            width=ui.Fraction(1),
                            height=20,
                            alignment=ui.Alignment.LEFT_CENTER,
                        )
                        self._ball_shape_model = self._ball_shape_combo.model
                        self._ball_shape_model.add_item_changed_fn(
                            lambda model, item: self._on_ball_shape_changed()
                        )

                    with ui.HStack(spacing=5):
                        ui.Label("IK Damping:", width=100)
                        self._ik_damping_slider = ui.FloatSlider(min=0.01, max=1.0, height=20)
                        self._ik_damping_slider.model.set_value(0.05)

                    with ui.HStack(spacing=5):
                        ui.Label("Smoothing:", width=100)
                        self._smoothing_slider = ui.FloatSlider(min=0.0, max=0.99, height=20)
                        self._smoothing_slider.model.set_value(0.8)

            ui.Spacer(height=4)

            with ui.CollapsableFrame("Status", height=0, collapsed=False):
                with ui.VStack(spacing=5, height=0):
                    self._status_label = ui.Label("Ready", height=20, word_wrap=True)
                    with ui.HStack(spacing=5):
                        ui.Label("EE Position:", width=100)
                        self._ee_pos_label = ui.Label("N/A", height=20)
                    with ui.HStack(spacing=5):
                        ui.Label("EE Rotation:", width=100)
                        self._ee_rot_label = ui.Label("N/A", height=20)

    # ------------------------------------------------------------------
    # Step — driven by the parent container each app frame
    # ------------------------------------------------------------------

    def step(self, dt: float):
        """Tick the controller; called by RobotJoggerWidget on each app step."""
        if self._jogger_controller and self._jogger_controller.is_enabled():
            damping = self._ik_damping_slider.model.get_value_as_float()
            smoothing = self._smoothing_slider.model.get_value_as_float()
            self._jogger_controller.update(dt, damping, smoothing)

            ee_pos, ee_rot = self._jogger_controller.get_end_effector_pose()
            if ee_pos is not None:
                self._ee_pos_label.text = f"[{ee_pos[0]:.3f}, {ee_pos[1]:.3f}, {ee_pos[2]:.3f}]"
                self._ee_rot_label.text = f"[{ee_rot[0]:.2f}, {ee_rot[1]:.2f}, {ee_rot[2]:.2f}]"

    # ------------------------------------------------------------------
    # Load / stage selection
    # ------------------------------------------------------------------

    def _on_load_robot(self):
        self._robot_prim_path = self._robot_path_field.model.get_value_as_string()

        if not is_prim_path_valid(self._robot_prim_path):
            self._update_status(f"Error: Robot path '{self._robot_prim_path}' not found", error=True)
            return

        if self._robot_prim_path != self._end_effector_root_path:
            self._populate_end_effector_dropdown(self._robot_prim_path)

        self._end_effector_path = self._get_selected_end_effector_path()

        if self._end_effector_path and not is_prim_path_valid(self._end_effector_path):
            self._update_status(
                f"Error: End effector path '{self._end_effector_path}' not found", error=True
            )
            return

        if self._jogger_controller is not None:
            self._jogger_controller.shutdown()
            self._jogger_controller = None

        try:
            self._jogger_controller = JoggerController(
                robot_prim_path=self._robot_prim_path,
                end_effector_path=self._end_effector_path,
                ball_size=self._ball_size_slider.model.get_value_as_float(),
                ball_transparency=self._ball_transparency_slider.model.get_value_as_float(),
                ball_color=self._get_ball_color(),
                ball_shape=self._get_ball_shape(),
                instance_id=self._instance_id,
            )
            self._update_status(f"Robot loaded: {self._robot_prim_path}")
        except Exception as e:
            self._update_status(f"Error loading robot: {str(e)}", error=True)
            carb.log_error(f"Failed to load robot: {e}")

    def _on_use_selected_robot(self):
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            self._update_status("Error: No USD stage is open", error=True)
            return

        selected_paths = omni.usd.get_context().get_selection().get_selected_prim_paths()
        if not selected_paths:
            self._update_status("Error: Select a robot prim in the stage first", error=True)
            return

        invalid_paths = []
        for selected_path in selected_paths:
            prim = stage.GetPrimAtPath(selected_path)
            if not prim or not prim.IsValid():
                invalid_paths.append(selected_path)
                continue

            robot_path, articulation_root_path = self._resolve_robot_selection(prim)
            if articulation_root_path:
                self._robot_prim_path = robot_path
                self._robot_path_field.model.set_value(robot_path)
                options = self._populate_end_effector_dropdown(robot_path)
                self._update_status(
                    f"Selected robot: {robot_path} ({len(options)} end effectors)"
                )
                return

        selected_display = ", ".join(selected_paths)
        if invalid_paths:
            self._update_status(
                f"Error: Selection is not valid: {', '.join(invalid_paths)}", error=True
            )
        else:
            self._update_status(
                f"Error: Selection is not a robot articulation: {selected_display}", error=True
            )

    # ------------------------------------------------------------------
    # End-effector helpers
    # ------------------------------------------------------------------

    def _resolve_articulation_root_path(self, prim):
        for candidate in Usd.PrimRange(prim):
            if candidate.HasAPI(UsdPhysics.ArticulationRootAPI):
                return candidate.GetPath().pathString
        candidate = prim.GetParent()
        while candidate and candidate.IsValid():
            if candidate.HasAPI(UsdPhysics.ArticulationRootAPI):
                return candidate.GetPath().pathString
            candidate = candidate.GetParent()
        return None

    def _resolve_robot_selection(self, prim):
        fallback = (prim.GetPath().pathString, None)
        candidate = prim
        while candidate and candidate.IsValid():
            articulation_root_path = self._find_articulation_root_below(candidate)
            if articulation_root_path:
                candidate_path = candidate.GetPath().pathString
                candidate_options = self._find_end_effector_options(candidate)
                if candidate_options:
                    return candidate_path, articulation_root_path
                if fallback[1] is None:
                    fallback = (candidate_path, articulation_root_path)
            candidate = candidate.GetParent()
        return fallback

    def _find_articulation_root_below(self, prim):
        for candidate in Usd.PrimRange(prim):
            if candidate.HasAPI(UsdPhysics.ArticulationRootAPI):
                return candidate.GetPath().pathString
        return None

    def _populate_end_effector_dropdown(self, robot_prim_path):
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            self._rebuild_end_effector_dropdown([], status_label="No stage")
            self._end_effector_root_path = ""
            return []

        robot_prim = stage.GetPrimAtPath(robot_prim_path)
        if not robot_prim or not robot_prim.IsValid():
            self._rebuild_end_effector_dropdown([], status_label="Robot not found")
            self._end_effector_root_path = ""
            return []

        articulation_root_path = self._resolve_articulation_root_path(robot_prim)
        if not articulation_root_path:
            self._rebuild_end_effector_dropdown([], status_label="No articulation")
            self._end_effector_root_path = ""
            return []

        options = self._find_end_effector_options(robot_prim)
        selected_path = self._end_effector_path if self._end_effector_path else None
        default_index = self._default_end_effector_index(options, selected_path)
        self._end_effector_root_path = robot_prim_path
        self._rebuild_end_effector_dropdown(options, default_index=default_index)
        return options

    def _find_end_effector_options(self, robot_prim):
        root_path = robot_prim.GetPath().pathString
        options = []
        seen_paths = set()
        for prim in Usd.PrimRange(robot_prim):
            if prim == robot_prim or not self._is_end_effector_option(prim):
                continue
            prim_path = prim.GetPath().pathString
            if prim_path in seen_paths:
                continue
            seen_paths.add(prim_path)
            options.append((self._format_end_effector_label(root_path, prim_path), prim_path))
        return options

    def _is_end_effector_option(self, prim):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) or "IsaacLinkAPI" in prim.GetAppliedSchemas():
            return True
        name = prim.GetName().lower()
        link_keywords = ("ee", "end_effector", "tool", "tcp", "flange", "hand", "gripper", "wrist")
        if not any(keyword in name for keyword in link_keywords):
            return False
        type_name = prim.GetTypeName()
        return type_name in ("Xform", "Mesh") or prim.IsA(UsdGeom.Xformable)

    def _format_end_effector_label(self, root_path, prim_path):
        if prim_path == root_path:
            return prim_path.rsplit("/", 1)[-1]
        prefix = f"{root_path}/"
        if prim_path.startswith(prefix):
            return prim_path[len(prefix):]
        return prim_path

    def _default_end_effector_index(self, options, selected_path=None):
        if not options:
            return 0
        if selected_path:
            for index, (_, path) in enumerate(options):
                if path == selected_path:
                    return index
        best_index = len(options) - 1
        best_score = -1
        for index, (label, path) in enumerate(options):
            text = f"{label} {path}".lower()
            score = 0
            for keyword, value in (
                ("tool0", 100), ("tcp", 95), ("end_effector", 90), ("ee_link", 85),
                ("panda_hand", 80), ("hand", 70), ("flange", 65), ("wrist_3_link", 60),
                ("gripper", 55), ("finger", 30),
            ):
                if keyword in text:
                    score = max(score, value)
            if score > best_score:
                best_score = score
                best_index = index
        return best_index

    def _rebuild_end_effector_dropdown(self, options, default_index=0, status_label="No end effectors"):
        if self._ee_dropdown_frame is None:
            return
        self._ee_dropdown_frame.clear()
        self._end_effector_options = list(options)
        labels = [label for label, _ in self._end_effector_options]
        enabled = bool(labels)
        if not labels:
            labels = [status_label]
            default_index = 0
        default_index = max(0, min(int(default_index), len(labels) - 1))
        with self._ee_dropdown_frame:
            self._ee_combo = ui.ComboBox(
                default_index, *labels,
                width=ui.Fraction(1), height=20,
                alignment=ui.Alignment.LEFT_CENTER,
            )
            self._ee_combo.enabled = enabled
            self._ee_combo_model = self._ee_combo.model
            self._ee_combo_model.add_item_changed_fn(
                lambda model, item: self._on_end_effector_changed()
            )
        self._on_end_effector_changed()

    def _on_end_effector_changed(self):
        self._end_effector_path = self._get_selected_end_effector_path()

    def _get_selected_end_effector_path(self):
        if not self._end_effector_options or self._ee_combo_model is None:
            return ""
        index_model = self._ee_combo_model.get_item_value_model()
        index = index_model.get_value_as_int()
        if index < 0 or index >= len(self._end_effector_options):
            return ""
        return self._end_effector_options[index][1]

    def _get_use_selected_robot_icon(self):
        icon_path = os.path.join(os.path.dirname(__file__), "icons", "use_stage_selection.svg")
        return icon_path if os.path.exists(icon_path) else None

    # ------------------------------------------------------------------
    # Jogging controls
    # ------------------------------------------------------------------

    def _is_kinematic_mode(self) -> bool:
        if self._jog_mode_model is None:
            return False
        return self._jog_mode_model.get_item_value_model().get_value_as_int() == 1

    def _on_toggle_jogging(self, enabled):
        if self._jogger_controller is None:
            self._update_status("Error: Load robot first", error=True)
            return False
        try:
            if enabled:
                kinematic = self._is_kinematic_mode()
                self._jogger_controller.enable(kinematic=kinematic)
                if kinematic:
                    self._update_status("Kinematic jogging enabled — Move the marker with the viewport gizmos")
                else:
                    self._update_status("Jogging enabled - Move the marker with the viewport gizmos")
            else:
                self._jogger_controller.disable()
                self._update_status("Jogging disabled")
            return True
        except Exception as e:
            self._update_status(f"Error toggling jogging: {str(e)}", error=True)
            return False

    def _on_ball_size_changed(self, size):
        if self._jogger_controller:
            self._jogger_controller.set_ball_size(size)

    def _on_ball_transparency_changed(self, transparency):
        if self._jogger_controller:
            self._jogger_controller.set_ball_transparency(transparency)

    def _on_ball_color_changed(self):
        if self._jogger_controller:
            self._jogger_controller.set_ball_color(self._get_ball_color())

    def _on_ball_shape_changed(self):
        if self._jogger_controller:
            self._jogger_controller.set_ball_shape(self._get_ball_shape())

    def _get_ball_color(self):
        color = []
        for item in self._ball_color_model.get_item_children():
            color.append(self._ball_color_model.get_item_value_model(item).get_value_as_float())
        return color[:3]

    def _get_ball_shape(self):
        if self._ball_shape_model is None:
            return _BALL_SHAPE_OPTIONS[0][1]
        index = self._ball_shape_model.get_item_value_model().get_value_as_int()
        index = max(0, min(index, len(_BALL_SHAPE_OPTIONS) - 1))
        return _BALL_SHAPE_OPTIONS[index][1]

    def _update_status(self, message, error=False):
        if self._status_label is not None:
            self._status_label.text = message
        if error:
            carb.log_warn(message)

    def shutdown(self):
        if self._jogger_controller:
            self._jogger_controller.shutdown()
            self._jogger_controller = None


# ---------------------------------------------------------------------------
# Multi-robot container widget
# ---------------------------------------------------------------------------

class RobotJoggerWidget:
    """Container widget that manages one or more RobotJoggerPanel instances.

    Public interface is identical to the original single-robot widget so
    ``extension.py`` requires no changes.
    """

    def __init__(self):
        # Each entry is a (RobotJoggerPanel, ui.CollapsableFrame) pair.
        # The frame is the collapsable wrapper created for that panel; storing
        # it lets us call frame.destroy() when the panel is removed.
        self._panels = []
        self._next_id = 0        # monotonically increasing; never reused
        self._panels_vstack = None

        # Single subscription drives all panels — avoids N duplicate callbacks.
        self._update_sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
            self._on_app_step
        )

        self._build_ui()
        # Open with one panel so the experience mirrors the original widget.
        self._add_robot()

    # ------------------------------------------------------------------
    # Top-level UI skeleton
    # ------------------------------------------------------------------

    def _build_ui(self):
        with ui.VStack(spacing=5, height=0):
            with ui.HStack(spacing=5, height=28):
                btn_builder("", text="+ Add Robot", on_clicked_fn=lambda: self._add_robot())

            ui.Spacer(height=4)

            with ui.CollapsableFrame("Instructions", height=0, collapsed=True):
                with ui.VStack(spacing=5, height=0):
                    ui.Label(
                        "1. Load your robots into the scene\n"
                        "2. For each robot panel: select the prim and click S, or type the path\n"
                        "3. Choose the end effector from the dropdown\n"
                        "4. Click 'Load Robot'\n"
                        "5. Select Jog Mode:\n"
                        "   • Simulation — press Play first, then Enable Jogging\n"
                        "   • Kinematic — Enable Jogging without pressing Play; pose is saved on disable\n"
                        "6. Click 'Enable Jogging'\n"
                        "7. Move or rotate each marker with the viewport gizmos\n"
                        "8. Use '+ Add Robot' to add more; '✕ Remove' to remove one",
                        height=0,
                        word_wrap=True,
                    )

            ui.Spacer(height=4)

            # Panels are appended here dynamically.
            self._panels_vstack = ui.VStack(spacing=8, height=0)

    # ------------------------------------------------------------------
    # Add / remove panels
    # ------------------------------------------------------------------

    def _add_robot(self):
        """Append a new robot panel to the UI."""
        instance_id = str(self._next_id)
        panel_number = self._next_id + 1
        # Use 1-based numbering in both the UI title and the default prim path so
        # they stay synchronized ("Robot 2" -> "/World/Robot_2").
        default_path = f"/World/Robot_{panel_number}"

        panel = RobotJoggerPanel(instance_id=instance_id, default_robot_path=default_path)

        # Append into the persistent VStack — no full rebuild needed.
        with self._panels_vstack:
            wrapper_frame = ui.CollapsableFrame(
                f"Robot {panel_number}",
                height=0,
                collapsed=False,
            )
            with wrapper_frame:
                with ui.VStack(spacing=4, height=0):
                    # Capture the panel object (not an index) so the closure
                    # remains valid even after other panels are removed.
                    btn_builder(
                        "",
                        text="✕ Remove This Robot",
                        on_clicked_fn=lambda p=panel: self._remove_robot(p),
                    )
                    panel._build_ui()

        self._panels.append((panel, wrapper_frame))
        self._next_id += 1

    def _remove_robot(self, panel: RobotJoggerPanel):
        """Shut down and remove the panel identified by object identity."""
        for i, (p, frame) in enumerate(self._panels):
            if p is panel:
                p.shutdown()
                frame.visible = False
                frame.destroy()
                del self._panels[i]
                return

    # ------------------------------------------------------------------
    # Per-frame update
    # ------------------------------------------------------------------

    def _on_app_step(self, event):
        dt = 0.0
        if hasattr(event, "payload") and isinstance(event.payload, dict):
            dt = float(event.payload.get("dt", 0.0) or 0.0)
        for panel, _ in list(self._panels):
            panel.step(dt)

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def shutdown(self):
        self._update_sub = None
        for panel, _ in self._panels:
            panel.shutdown()
        self._panels.clear()
