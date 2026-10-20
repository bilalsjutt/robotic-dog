"""Build the policy's 48-dim observation from a plain MjData.

Mirrors Joystick._get_obs in mujoco_playground/_src/locomotion/go1/joystick.py
(the "state" key), without noise:

  0:3   local linear velocity (local_linvel sensor)
  3:6   gyro (gyro sensor)
  6:9   gravity in the IMU frame: site_xmat[imu].T @ [0, 0, -1]
  9:21  joint angles minus default pose
  21:33 joint velocities
  33:45 the action from TWO policy steps ago (see below)
  45:48 command (x_vel, y_vel, yaw_vel)

Call it straight after mj_step, without mj_forward in between: training read
sensors with the same (pre-integration) timing.

Action lag: Joystick.step builds the observation *before* it updates
info["last_act"], so the obs produced by stepping with action a_t carries
a_{t-1}. The policy was trained choosing a_{t+1} from an obs containing a_{t-1};
the control loop must feed the same lag (two-deep action buffer).

The handstand policy (Handstand._get_obs, go1/handstand.py) reads the same
first 45 values and no command: build_handstand_observation. Its step() also
builds the obs before updating last_act, so the same two-deep lag applies.

The get-up policy (Getup._get_obs, go1/getup.py) reads 42 values: the same
block WITHOUT the leading linear velocity (it starts at the gyro), and no
command: build_getup_observation. Getup.step also builds the obs before
updating last_act: same lag.
"""

import mujoco
import numpy as np

OBS_SIZE = 48
HANDSTAND_OBS_SIZE = 45
GETUP_OBS_SIZE = 42
_GRAVITY = np.array([0.0, 0.0, -1.0])


def _sensor(mj_model: mujoco.MjModel, mj_data: mujoco.MjData, name: str) -> np.ndarray:
    sensor = mj_model.sensor(name)
    adr = sensor.adr[0]
    return mj_data.sensordata[adr : adr + sensor.dim[0]]


def _actuated_joint_addrs(mj_model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """qpos / qvel addresses of each actuator's joint, in actuator order."""
    joint_ids = mj_model.actuator_trnid[:, 0]
    return mj_model.jnt_qposadr[joint_ids], mj_model.jnt_dofadr[joint_ids]


def _proprioception(
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    lagged_action: np.ndarray,
    linvel: bool = True,
) -> np.ndarray:
    """The 45 values walking and handstand start with (slots 0:45 above);
    without the linear velocity (3:45), what the get-up policy reads."""
    qpos_adr, qvel_adr = _actuated_joint_addrs(mj_model)
    default_pose = mj_model.keyframe("home").qpos[qpos_adr]
    imu_xmat = mj_data.site_xmat[mj_model.site("imu").id].reshape(3, 3)
    return np.concatenate([
        _sensor(mj_model, mj_data, "local_linvel") if linvel else np.zeros(0),
        _sensor(mj_model, mj_data, "gyro"),
        imu_xmat.T @ _GRAVITY,
        mj_data.qpos[qpos_adr] - default_pose,
        mj_data.qvel[qvel_adr],
        lagged_action,
    ])


def build_observation(
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    lagged_action: np.ndarray,
    command: np.ndarray,
) -> np.ndarray:
    obs = np.concatenate([
        _proprioception(mj_model, mj_data, lagged_action), command
    ]).astype(np.float32)
    assert obs.shape == (OBS_SIZE,), obs.shape
    return obs


def build_handstand_observation(
    mj_model: mujoco.MjModel, mj_data: mujoco.MjData, lagged_action: np.ndarray
) -> np.ndarray:
    obs = _proprioception(mj_model, mj_data, lagged_action).astype(np.float32)
    assert obs.shape == (HANDSTAND_OBS_SIZE,), obs.shape
    return obs


def build_getup_observation(
    mj_model: mujoco.MjModel, mj_data: mujoco.MjData, lagged_action: np.ndarray
) -> np.ndarray:
    obs = _proprioception(mj_model, mj_data, lagged_action, linvel=False).astype(np.float32)
    assert obs.shape == (GETUP_OBS_SIZE,), obs.shape
    return obs
