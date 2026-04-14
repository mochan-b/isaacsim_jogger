"""
Robot Jogger Widget
Main UI and logic for interactive robot jogging
"""

import os
import omni.ui as ui
import omni.kit.app
import omni.timeline
import omni.usd
from omni.isaac.ui.ui_utils import btn_builder, state_btn_builder, str_builder
import carb
from omni.isaac.core.utils.prims import is_prim_path_valid
from pxr import Usd, UsdGeom, UsdPhysics
from .jogger_controller import JoggerController


class RobotJoggerWidget:
    """UI Widget for robot jogger controls"""
    
    def __init__(self):
        self._robot = None
        self._jogger_controller = None
        self._update_sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
            self._on_app_step
        )
        self._is_playing = False
        self._robot_prim_path = "/World/Robot"
        self._end_effector_path = ""
        self._end_effector_root_path = ""
        self._end_effector_options = []
        self._ee_combo = None
        self._ee_combo_model = None
        self._ee_dropdown_frame = None
        self._use_selected_robot_icon = self._get_use_selected_robot_icon()

        self._build_ui()
        
    def _build_ui(self):
        """Build the UI elements"""
        with ui.VStack(spacing=5):
            # Title
            ui.Label("Robot Jogger", height=30, alignment=ui.Alignment.CENTER)
            ui.Spacer(height=5)
            
            # Robot Setup Section
            with ui.CollapsableFrame("Robot Setup", height=0):
                with ui.VStack(spacing=5, height=0):
                    # Robot prim path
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
                        self._use_selected_robot_btn = ui.Button(
                            "" if self._use_selected_robot_icon else "S",
                            **button_kwargs,
                        )
                    
                    # End effector path
                    with ui.HStack(spacing=5):
                        ui.Label("End Effector:", width=100)
                        self._ee_dropdown_frame = ui.Frame(height=20)
                        self._rebuild_end_effector_dropdown([], status_label="Select robot first")
                    
                    # Load robot button
                    self._load_btn = btn_builder("Load Robot", on_clicked_fn=lambda: self._on_load_robot())
            
            ui.Spacer(height=10)
            
            # Jogger Controls Section
            with ui.CollapsableFrame("Jogger Controls", height=0):
                with ui.VStack(spacing=5, height=0):
                    # Enable/Disable jogging
                    with ui.HStack(spacing=5):
                        self._enable_btn = state_btn_builder(
                            "Jogging",
                            a_text="Enable Jogging",
                            b_text="Disable Jogging",
                            on_clicked_fn=lambda a: self._on_toggle_jogging(a)
                        )
                    
                    # Ball visibility
                    with ui.HStack(spacing=5):
                        ui.Label("Ball Size:", width=100)
                        self._ball_size_slider = ui.FloatSlider(min=0.01, max=0.2, height=20)
                        self._ball_size_slider.model.set_value(0.05)
                        self._ball_size_slider.model.add_value_changed_fn(
                            lambda m: self._on_ball_size_changed(m.get_value_as_float())
                        )
                    
                    # IK damping factor
                    with ui.HStack(spacing=5):
                        ui.Label("IK Damping:", width=100)
                        self._ik_damping_slider = ui.FloatSlider(min=0.01, max=1.0, height=20)
                        self._ik_damping_slider.model.set_value(0.05)
                    
                    # Motion smoothing
                    with ui.HStack(spacing=5):
                        ui.Label("Smoothing:", width=100)
                        self._smoothing_slider = ui.FloatSlider(min=0.0, max=0.99, height=20)
                        self._smoothing_slider.model.set_value(0.8)
            
            ui.Spacer(height=10)
            
            # Status Section
            with ui.CollapsableFrame("Status", height=0, collapsed=False):
                with ui.VStack(spacing=5, height=0):
                    self._status_label = ui.Label("Ready", height=20, word_wrap=True)
                    
                    # Current EE position
                    with ui.HStack(spacing=5):
                        ui.Label("EE Position:", width=100)
                        self._ee_pos_label = ui.Label("N/A", height=20)
                    
                    # Current EE orientation
                    with ui.HStack(spacing=5):
                        ui.Label("EE Rotation:", width=100)
                        self._ee_rot_label = ui.Label("N/A", height=20)
            
            ui.Spacer(height=10)
            
            # Instructions
            with ui.CollapsableFrame("Instructions", height=0, collapsed=True):
                with ui.VStack(spacing=5, height=0):
                    instructions = (
                        "1. Load your robot into the scene\n"
                        "2. Select the robot prim and click the stage-selection button, or enter the robot prim path\n"
                        "3. Choose the end effector from the dropdown\n"
                        "4. Click 'Load Robot'\n"
                        "5. Press Play in Isaac Sim\n"
                        "6. Click 'Enable Jogging'\n"
                        "7. Move or rotate the orange target with the viewport gizmos, or hold Ctrl and drag it for position\n"
                        "8. Adjust ball size and IK settings as needed"
                    )
                    ui.Label(instructions, height=0, word_wrap=True)
    
    def _on_load_robot(self):
        """Load the robot and setup jogger controller"""
        self._robot_prim_path = self._robot_path_field.model.get_value_as_string()

        # Validate paths
        if not is_prim_path_valid(self._robot_prim_path):
            self._update_status(f"Error: Robot path '{self._robot_prim_path}' not found", error=True)
            return

        if self._robot_prim_path != self._end_effector_root_path:
            self._populate_end_effector_dropdown(self._robot_prim_path)

        self._end_effector_path = self._get_selected_end_effector_path()

        if self._end_effector_path and not is_prim_path_valid(self._end_effector_path):
            self._update_status(f"Error: End effector path '{self._end_effector_path}' not found", error=True)
            return
        
        if self._jogger_controller is not None:
            self._jogger_controller.shutdown()
            self._jogger_controller = None
        
        # Create jogger controller
        try:
            self._jogger_controller = JoggerController(
                robot_prim_path=self._robot_prim_path,
                end_effector_path=self._end_effector_path,
                ball_size=self._ball_size_slider.model.get_value_as_float()
            )
            
            self._update_status(f"Robot loaded: {self._robot_prim_path}")
            
        except Exception as e:
            self._update_status(f"Error loading robot: {str(e)}", error=True)
            carb.log_error(f"Failed to load robot: {e}")

    def _on_use_selected_robot(self):
        """Populate the robot path from the current Isaac Sim stage selection."""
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
            self._update_status(f"Error: Selection is not valid: {', '.join(invalid_paths)}", error=True)
        else:
            self._update_status(
                f"Error: Selection is not a robot articulation: {selected_display}",
                error=True,
            )

    def _resolve_articulation_root_path(self, prim):
        """Return the articulation root at, under, or above prim."""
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
        """Return the robot container path and articulation root for selection."""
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
        """Populate the end-effector dropdown with rigid bodies under robot."""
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
        """Return link-like prims that can be used as end-effector targets."""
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
        link_keywords = (
            "ee",
            "end_effector",
            "tool",
            "tcp",
            "flange",
            "hand",
            "gripper",
            "wrist",
        )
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
                ("tool0", 100),
                ("tcp", 95),
                ("end_effector", 90),
                ("ee_link", 85),
                ("panda_hand", 80),
                ("hand", 70),
                ("flange", 65),
                ("wrist_3_link", 60),
                ("gripper", 55),
                ("finger", 30),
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
                default_index,
                *labels,
                width=ui.Fraction(1),
                height=20,
                alignment=ui.Alignment.LEFT_CENTER,
            )
            self._ee_combo.enabled = enabled
            self._ee_combo_model = self._ee_combo.model
            self._ee_combo_model.add_item_changed_fn(lambda model, item: self._on_end_effector_changed())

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
        """Return the local stage-selection icon path when available."""
        icon_path = os.path.join(
            "icons",
            "use_stage_selection.svg",
        )
        icon_path = os.path.join(os.path.dirname(__file__), icon_path)
        return icon_path if os.path.exists(icon_path) else None

    def _on_toggle_jogging(self, enabled):
        """Enable or disable jogging mode"""
        if self._jogger_controller is None:
            self._update_status("Error: Load robot first", error=True)
            return False
        
        try:
            if enabled:
                self._jogger_controller.enable()
                self._update_status("Jogging enabled - Hold Ctrl and drag the ball")
            else:
                self._jogger_controller.disable()
                self._update_status("Jogging disabled")
            return True
        except Exception as e:
            self._update_status(f"Error toggling jogging: {str(e)}", error=True)
            return False
    
    def _on_ball_size_changed(self, size):
        """Update ball size"""
        if self._jogger_controller:
            self._jogger_controller.set_ball_size(size)
    
    def _on_physics_step(self, step_size):
        """Called every physics step"""
        if self._jogger_controller and self._jogger_controller.is_enabled():
            # Update jogger controller
            damping = self._ik_damping_slider.model.get_value_as_float()
            smoothing = self._smoothing_slider.model.get_value_as_float()
            
            self._jogger_controller.update(step_size, damping, smoothing)
            
            # Update UI with current EE pose
            ee_pos, ee_rot = self._jogger_controller.get_end_effector_pose()
            if ee_pos is not None:
                self._ee_pos_label.text = f"[{ee_pos[0]:.3f}, {ee_pos[1]:.3f}, {ee_pos[2]:.3f}]"
                self._ee_rot_label.text = f"[{ee_rot[0]:.2f}, {ee_rot[1]:.2f}, {ee_rot[2]:.2f}]"

    def _on_app_step(self, event):
        if not omni.timeline.get_timeline_interface().is_playing():
            return
        dt = 0.0
        if hasattr(event, "payload") and isinstance(event.payload, dict):
            dt = float(event.payload.get("dt", 0.0) or 0.0)
        self._on_physics_step(dt)
    
    def _update_status(self, message, error=False):
        """Update status label"""
        self._status_label.text = message
        if error:
            carb.log_warn(message)
    
    def shutdown(self):
        """Cleanup when widget is destroyed"""
        if self._jogger_controller:
            self._jogger_controller.shutdown()
            self._jogger_controller = None

        self._update_sub = None
