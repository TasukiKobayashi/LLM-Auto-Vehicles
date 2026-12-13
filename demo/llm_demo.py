"""
LMDrive closed-loop control demo (CPU, no CARLA, no model weights).

The real LMDrive pipeline is:

    sensors -> Memfuser vision encoder -> Q-Former -> frozen 7B LLM
            -> waypoint head -> control_pid() + PIDController -> CARLA

That needs ~14GB+ VRAM and the CARLA simulator, so it cannot run on a 4GB
laptop GPU. This demo keeps the *real* bottom of that pipeline -- LMDrive's
own PIDController and a faithful reproduction of its control_pid() -- and
replaces the heavy "vision encoder + LLM + waypoint head" with a small
rule-based brain that turns a natural-language instruction into waypoints.

So what you see executing is the genuine LMDrive control law closing the loop
around a simulated vehicle, driven by language instructions.

Real code reused:   leaderboard/team_code/pid_controller.py  (PIDController)
Faithfully copied:  control_pid() from leaderboard/team_code/lmdriver_agent.py:581
PID gains:          leaderboard/team_code/lmdriver_config.py
"""

import os
import sys
import math
import numpy as np

# --- import the REAL LMDrive PIDController from the repo -------------------
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "leaderboard", "team_code"))
from pid_controller import PIDController  # noqa: E402  (genuine repo file)


# --- the REAL LMDrive control config (lmdriver_config.py) ------------------
class Config:
    turn_KP, turn_KI, turn_KD, turn_n = 1.25, 0.75, 0.3, 40
    speed_KP, speed_KI, speed_KD, speed_n = 5.0, 0.5, 1.0, 40
    max_throttle = 0.75
    brake_speed = 0.1
    brake_ratio = 1.1
    clip_delta = 0.35


# --- faithful reproduction of LMDrive's control_pid (lmdriver_agent.py:581) -
class LMDriveController:
    def __init__(self, config):
        self.config = config
        self.turn_controller = PIDController(config.turn_KP, config.turn_KI,
                                             config.turn_KD, config.turn_n)
        self.speed_controller = PIDController(config.speed_KP, config.speed_KI,
                                              config.speed_KD, config.speed_n)

    def control_pid(self, waypoints, velocity):
        """Verbatim logic from leaderboard/team_code/lmdriver_agent.py:581."""
        assert waypoints.shape[0] == 5
        waypoints = np.array(waypoints, dtype=np.float64)
        waypoints[:, 1] *= -1               # flip y (forward is negative)
        speed = velocity

        desired_speed = np.linalg.norm(waypoints[0] - waypoints[1]) * 2.0
        brake = (desired_speed < self.config.brake_speed
                 or (speed / max(desired_speed, 1e-5)) > self.config.brake_ratio)

        aim = (waypoints[1] + waypoints[0]) / 2.0
        angle = np.degrees(np.pi / 2 - np.arctan2(aim[1], aim[0])) / 90
        if speed < 0.01:
            angle = 0.0
        steer = self.turn_controller.step(angle)
        steer = np.clip(steer, -1.0, 1.0)

        delta = np.clip(desired_speed - speed, 0.0, self.config.clip_delta)
        throttle = self.speed_controller.step(delta)
        throttle = np.clip(throttle, 0.0, self.config.max_throttle)
        throttle = throttle if not brake else 0.0
        return float(steer), float(throttle), bool(brake), float(desired_speed)


# --- stand-in for the vision-encoder + LLM + waypoint head -----------------
# The real model emits 5 future (x, y) waypoints in the ego frame. Here a tiny
# rule-based "brain" maps an instruction to that same 5x2 waypoint tensor.
class MockLMDriveBrain:
    INSTRUCTIONS = ("go straight", "turn left", "turn right", "stop")

    def predict_waypoints(self, instruction, speed):
        # In LMDrive's control_pid frame, "straight ahead" lies along -y (so that
        # the steering angle is ~0). We generate 5 waypoints in that frame.
        step = 0.6 + 0.25 * min(speed, 6.0)
        if instruction == "stop":
            step, curve = 0.02, 0.0   # tiny spacing -> desired_speed ~0 -> brake
        elif instruction == "turn left":
            curve = +0.16
        elif instruction == "turn right":
            curve = -0.16
        else:                          # go straight
            curve = 0.0
        wps = []
        x, y = 0.0, 0.0
        heading = -math.pi / 2         # forward = -y in this frame
        for _ in range(5):
            heading += curve
            x += step * math.cos(heading)
            y += step * math.sin(heading)
            wps.append((x, y))
        end_prob = 1.0 if instruction == "stop" else 0.0
        return np.array(wps), end_prob


# --- simple kinematic bicycle vehicle (stands in for CARLA physics) --------
class Vehicle:
    def __init__(self):
        self.x = self.y = 0.0
        self.yaw = math.pi / 2     # facing +Y (north), matches map below
        self.speed = 0.0           # m/s
        self.wheel_base = 2.8

    def step(self, steer, throttle, brake, dt=0.1):
        accel = 6.0 * throttle - (8.0 if brake else 0.5)   # m/s^2
        self.speed = max(0.0, self.speed + accel * dt)
        # steer in [-1,1] -> front-wheel angle up to ~35 deg
        delta = math.radians(35.0) * steer
        self.yaw += (self.speed / self.wheel_base) * math.tan(delta) * dt
        self.x += self.speed * math.cos(self.yaw) * dt
        self.y += self.speed * math.sin(self.yaw) * dt


# --- the closed loop -------------------------------------------------------
def run(schedule, dt=0.1):
    brain = MockLMDriveBrain()
    ctrl = LMDriveController(Config())
    car = Vehicle()
    traj, events = [], []
    t = 0.0
    print(f"{'t(s)':>5} {'instruction':<12} {'speed':>6} {'steer':>6} "
          f"{'thr':>5} {'brk':>4}  pos(x,y)")
    print("-" * 64)
    for instruction, duration in schedule:
        events.append((car.x, car.y, instruction))
        for _ in range(int(duration / dt)):
            wps, end_prob = brain.predict_waypoints(instruction, car.speed)
            steer, throttle, brake, dspeed = ctrl.control_pid(wps, car.speed)
            car.step(steer, throttle, brake, dt)
            traj.append((car.x, car.y))
            if abs(t * 10 - round(t * 10)) < 1e-6 and round(t, 1) % 1.0 < 1e-6:
                print(f"{t:5.1f} {instruction:<12} {car.speed:6.2f} "
                      f"{steer:6.2f} {throttle:5.2f} {int(brake):>4}  "
                      f"({car.x:6.1f},{car.y:6.1f})")
            t += dt
    return np.array(traj), events


def ascii_map(traj, events, w=58, h=24):
    xs, ys = traj[:, 0], traj[:, 1]
    minx, maxx = xs.min() - 2, xs.max() + 2
    miny, maxy = ys.min() - 2, ys.max() + 2
    spanx = max(maxx - minx, 1e-3)
    spany = max(maxy - miny, 1e-3)
    grid = [[" "] * w for _ in range(h)]

    def cell(x, y):
        cx = int((x - minx) / spanx * (w - 1))
        cy = int((maxy - y) / spany * (h - 1))   # invert: north is up
        return max(0, min(h - 1, cy)), max(0, min(w - 1, cx))

    for x, y in traj:
        r, c = cell(x, y)
        grid[r][c] = "."
    for x, y, label in events:
        r, c = cell(x, y)
        grid[r][c] = "*"
    sr, sc = cell(traj[0, 0], traj[0, 1]); grid[sr][sc] = "S"
    er, ec = cell(traj[-1, 0], traj[-1, 1]); grid[er][ec] = "E"
    print("\nTop-down trajectory (north = up):")
    print("+" + "-" * w + "+")
    for row in grid:
        print("|" + "".join(row) + "|")
    print("+" + "-" * w + "+")
    print("  S = start   E = end   * = new instruction   . = path")
    for x, y, label in events:
        print(f"   * at ({x:5.1f},{y:5.1f}): \"{label}\"")


def save_plot(traj, events, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"\n(matplotlib unavailable, skipping PNG: {e})")
        return
    plt.figure(figsize=(6, 6))
    plt.plot(traj[:, 0], traj[:, 1], "-", lw=2, label="vehicle path")
    plt.plot(traj[0, 0], traj[0, 1], "go", ms=10, label="start")
    plt.plot(traj[-1, 0], traj[-1, 1], "rs", ms=10, label="end")
    for x, y, label in events:
        plt.annotate(label, (x, y), fontsize=8,
                     textcoords="offset points", xytext=(6, 6))
        plt.plot(x, y, "k*", ms=12)
    plt.axis("equal"); plt.grid(alpha=0.3); plt.legend()
    plt.title("LMDrive control demo - instruction-driven closed loop")
    plt.xlabel("x (m)"); plt.ylabel("y (m)")
    plt.tight_layout(); plt.savefig(path, dpi=110)
    print(f"\nSaved trajectory plot -> {path}")


if __name__ == "__main__":
    # a scripted sequence of natural-language instructions
    schedule = [
        ("go straight", 3.0),
        ("turn left",   4.0),
        ("go straight", 3.0),
        ("turn right",  4.0),
        ("go straight", 2.0),
        ("stop",        2.0),
    ]
    traj, events = run(schedule)
    ascii_map(traj, events)
    save_plot(traj, events, os.path.join(os.path.dirname(__file__),
                                         "lmdrive_demo_trajectory.png"))
    print("\nDone. The PIDController above is the real LMDrive class; "
          "control_pid is reproduced verbatim from lmdriver_agent.py.")
