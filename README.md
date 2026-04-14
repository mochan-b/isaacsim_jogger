# Robot Jogger Extension for Isaac Sim

An interactive robot jogging extension that allows you to move a robot by manipulating a target marker near its end effector.

## Features

- **Interactive Targeting**: Control robot position and orientation with a visual target in the viewport
- **Real-time IK**: Uses simplified inverse kinematics to compute joint positions
- **Configurable Parameters**: Adjust ball size, IK damping, and motion smoothing
- **Visual Feedback**: Orange target with RGB axes shows the interaction point and orientation
- **Live Status Display**: View current end-effector position and orientation

## Installation

1. Copy the extension folder to your Isaac Sim extensions directory:
   ```
   ~/.local/share/ov/pkg/isaac_sim-*/exts/
   ```
   Or use a custom extension path.

2. In Isaac Sim, go to `Window > Extensions`

3. Enable "Robot Jogger" extension

## Usage

### Basic Setup

1. Load a robot into your scene (e.g., Franka, UR10, etc.)

2. Open the Robot Jogger window:
   - Menu: `Isaac Examples > Manipulation > Robot Jogger`

3. Configure robot paths:
   - **Robot Path**: USD path to your robot (e.g., `/World/Franka`)
   - **End Effector**: USD path to end effector link (e.g., `/World/Franka/panda_hand`)

4. Click **Load Robot**

5. Press **Play** in Isaac Sim to start simulation

6. Click **Enable Jogging**

### Dragging the Robot

1. Select the orange ball in the viewport

2. Move it with the translate gizmo, rotate it with the rotate gizmo, or hold **Ctrl** and drag it directly for position

3. The robot will follow the target position and orientation using inverse kinematics

### Parameter Tuning

- **Ball Size**: Adjust visibility and interaction area (0.01 - 0.2m)
- **IK Damping**: Control IK solver stability (0.01 - 1.0)
  - Lower values: More responsive but potentially unstable
  - Higher values: More stable but slower response
- **Smoothing**: Motion interpolation factor (0.0 - 0.99)
  - Lower values: Direct response
  - Higher values: Smoother, more filtered motion

## Implementation Details

### Architecture

The extension consists of three main components:

1. **extension.py**: Extension lifecycle and menu integration
2. **jogger_widget.py**: UI widget and user interaction logic
3. **jogger_controller.py**: Core jogging logic with IK solver

### IK Method

Currently uses a simplified numerical Jacobian approach with damped least squares:

```
dq = J^T * (J*J^T + λ²I)^-1 * error
```

### Limitations & Future Improvements

**Current Limitations:**
- Simplified IK solver fallback when articulation Jacobians are unavailable
- Basic mouse interaction (could use proper viewport raycasting)
- No collision avoidance

**Recommended Improvements:**
1. **Use Lula IK Solver**: Replace numerical IK with `omni.isaac.motion_generation` (Lula)
   ```python
   from omni.isaac.motion_generation import LulaKinematicsSolver
   ```

2. **Viewport Interaction**: Use proper raycasting for ball interaction
   ```python
   from omni.kit.viewport.utility import get_active_viewport
   from omni.physx import get_physx_scene_query_interface
   ```

3. **Collision Avoidance**: Integrate with motion planning for obstacle avoidance

4. **Joint Limits**: Use actual robot URDF joint limits

5. **Multi-DOF Control**: Support 6-DOF control (position + orientation)

## Example: Using with Franka Robot

```python
# In Isaac Sim, add Franka robot
import omni.isaac.core.utils.nucleus as nucleus
from omni.isaac.core.utils.stage import add_reference_to_stage

asset_path = nucleus.get_assets_root_path()
franka_path = asset_path + "/Isaac/Robots/Franka/franka_alt_fingers.usd"
add_reference_to_stage(franka_path, "/World/Franka")

# In Robot Jogger UI:
# Robot Path: /World/Franka
# End Effector: /World/Franka/panda_hand
```

## Advanced: Integrating Proper IK

For production use, replace the simplified IK with Lula:

```python
from omni.isaac.motion_generation import ArticulationKinematicsSolver, LulaKinematicsSolver

# Initialize Lula IK solver
kinematics_solver = LulaKinematicsSolver(
    robot_description_path="robot_descriptor.yaml",
    urdf_path="robot.urdf"
)

# Solve IK
action, success = kinematics_solver.compute_inverse_kinematics(
    target_position=target_pos,
    target_orientation=target_rot
)
```

## Troubleshooting

**Ball doesn't appear:**
- Check that robot path is correct
- Ensure simulation is playing
- Verify end effector path exists

**Robot doesn't move:**
- Check that "Enable Jogging" is activated
- Verify robot is not in a singular configuration
- Try adjusting IK damping parameter

**Unstable motion:**
- Increase IK damping value
- Increase smoothing value
- Reduce drag speed

## License

MIT License - See LICENSE file for details

## Contributing

Contributions welcome! Areas for improvement:
- Proper Lula IK integration
- Viewport raycasting for mouse interaction
- Orientation control
- Collision avoidance
- Joint limit handling
- Multi-robot support
