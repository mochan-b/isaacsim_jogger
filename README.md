# Robot Jogger Extension for Isaac Sim

An interactive robot jogging extension that allows you to move a robot by manipulating a target marker near its end effector.

## Features

- **Full 6-DOF Control**: Move and rotate the end effector using position and orientation IK
- **Dual IK Solver**: Numerical Jacobian DLS for real-time tracking; Lula analytic IK for high-precision settling (Franka, FR3, UR series)
- **Two Jog Modes**: Simulation mode (requires Play) and Kinematic mode (no Play needed; bakes the pose on disable)
- **Move in Simulation or Kinematic Mode**: Controllers actively move the robot in both Simulation (Play) and Kinematic (no Play) modes
- **Multi-Robot**: Add and control multiple robots simultaneously, each with its own independent marker
- **Marker Customization**: Adjust size, transparency, color, and shape (sphere, cube, cone, disc, flat arrow)
- **Auto End-Effector Discovery**: Detects available end-effector links from the robot's prim hierarchy
- **Joint Limit Enforcement**: Reads and respects joint limits from the USD articulation data
- **Live Status Display**: View current end-effector position and orientation

## Installation

1. Clone this repository to a location on your machine (or use your existing local checkout):

```
git clone https://github.com/mochan-b/isaacsim_jogger.git
```

2. Add the repository root to Isaac Sim's Custom Extension Paths:
- Open Isaac Sim and go to Window > Extensions (or Preferences > Extensions)
- Locate "Custom Extension Paths" (or the Extensions paths setting) and add the absolute path to the cloned repository (the folder that contains the `exts/` directory)
- Apply the change and restart Isaac Sim if required

3. In Isaac Sim, enable the "Robot Jogger" extension from Window > Extensions

## Usage

### Basic Setup

1. Load a robot into your scene (e.g., Franka, UR10, etc.)

2. Open the Robot Jogger window:
   - Menu: `Tools > Robotics > Robot Jogger`

3. Configure robot paths:
   - **Robot Path**: USD path to your robot (e.g., `/World/Franka`)
   - **End Effector**: USD path to end effector link (e.g., `/World/Franka/panda_hand`)

4. Click **Load Robot**

5. Press **Play** in Isaac Sim to start simulation

6. Click **Enable Jogging**

### Moving the Marker

Move the marker using the standard viewport gizmos:
- **Translate gizmo**: drag an axis arrow or plane handle to reposition the marker
- **Rotate gizmo**: drag a rotation ring to reorient the marker
- **Ctrl + left-drag**: free-form position drag in the viewport plane (no gizmo selection needed)

The robot follows the marker's position and orientation in real time using inverse kinematics.

### Jog Modes

| Mode | When to use |
|------|-------------|
| **Simulation** | Press **Play** in Isaac Sim first, then enable jogging. Physics simulation runs normally. |
| **Kinematic** | Enable jogging without pressing Play. PhysX runs silently; on disable the final pose is baked into the USD stage so the robot stays in place. |

### Parameter Tuning

- **Marker Size**: Adjust visibility and interaction area (0.01 - 0.2 m)
- **Transparency**: Control marker opacity (0.01 - 0.95)
- **Marker Color**: Pick a custom RGB color for each robot's marker
- **Shape**: Choose sphere, cube, cone, disc, or flat arrow
- **IK Damping**: Control IK solver stability (0.01 - 1.0)
  - Lower values: More responsive but potentially unstable
  - Higher values: More stable but slower response
- **Smoothing**: Motion interpolation factor (0.0 - 0.99)
  - Lower values: Direct response
  - Higher values: Smoother, more filtered motion

### Multi-Robot

Click **+ Add Robot** to add a panel for each robot in your scene. Each panel has its own marker and runs an independent IK controller. Use **✕ Remove This Robot** to remove a panel.

## Implementation Details

### Architecture

The extension consists of three main components:

1. **extension.py**: Extension lifecycle and menu integration
2. **jogger_widget.py**: UI widget and user interaction logic
3. **jogger_controller.py**: Core jogging logic with IK solver

### IK Method

Uses a two-stage approach:

1. **Damped Least Squares (DLS) Jacobian IK** — runs every physics step for real-time tracking:
   ```
   dq = Jᵀ (J Jᵀ + λ²I)⁻¹ e
   ```
   The 6-DOF error vector combines position error and orientation error (as a rotation vector). Orientation correction is blended in gradually once the position error is small enough to prevent wrist hunting. Joint deltas are clamped per step and clipped to the robot's joint limits.

2. **Lula analytic IK settle** — once the target is stationary, a one-shot Lula solve (`LulaKinematicsSolver`) provides a high-precision joint target. Supported robots: Franka/Panda, FR3, UR3/3e, UR5/5e, UR10/10e, UR16e. All other robots continue using DLS only.

## Example: Using with Franka Robot

```python
# In Isaac Sim, add Franka robot
import omni.isaac.core.utils.nucleus as nucleus
from omni.isaac.core.utils.stage import add_reference_to_stage

asset_path = nucleus.get_assets_root_path()
franka_path = asset_path + "/Isaac/Robots/Franka/franka_alt_fingers.usd"
add_reference_to_stage(franka_path, "/World/Franka")
```

In the Robot Jogger UI:
- Click the **S** (stage selection) button after selecting the `/World/Franka` prim, or type the path manually
- Choose an end effector from the dropdown (e.g. `panda_hand`)
- Click **Load Robot**, then **Enable Jogging**

Lula analytic IK will automatically activate for Franka once the marker is held still.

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
