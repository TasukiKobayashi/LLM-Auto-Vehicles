"""
Drive a car in a LIVE CARLA server using LMDrive's control approach.

- Connects to the running CARLA 0.9.10.1 server on localhost:2000.
- Spawns an ego vehicle and follows the road using CARLA map waypoints
  (these stand in for the 5 waypoints LMDrive's model would predict).
- Steers/accelerates with LMDrive's REAL PIDController class and the REAL
  control gains from leaderboard/team_code/lmdriver_config.py, using the same
  two-loop structure as LMDrive's control_pid(): a heading PID + a speed PID
  with the same brake rule (desired_speed < brake_speed or speed/desired > ratio).

The exact heading normalisation is adapted to CARLA's coordinate frame.
The 7B LLM is not involved (it doesn't fit in 4GB VRAM); this demonstrates the
control + closed-loop spine driving a real simulated vehicle.
"""
import os, sys, math, time, argparse

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EGG = r"E:/Minicar/Carla/CARLA_0.9.10.1/WindowsNoEditor/PythonAPI/carla/dist/carla-0.9.10-py3.7-win-amd64.egg"
sys.path.append(EGG)
sys.path.append(os.path.join(REPO, "leaderboard", "team_code"))
import carla
from pid_controller import PIDController   # the genuine LMDrive class


class Cfg:   # real values from lmdriver_config.py
    turn_KP, turn_KI, turn_KD, turn_n = 1.25, 0.75, 0.3, 40
    speed_KP, speed_KI, speed_KD, speed_n = 5.0, 0.5, 1.0, 40
    max_throttle, brake_speed, brake_ratio, clip_delta = 0.75, 0.1, 1.1, 0.35


def main(duration, target_kmh, steer_sign):
    cfg = Cfg()
    target_speed = target_kmh / 3.6   # m/s
    turn_ctrl = PIDController(cfg.turn_KP, cfg.turn_KI, cfg.turn_KD, cfg.turn_n)
    speed_ctrl = PIDController(cfg.speed_KP, cfg.speed_KI, cfg.speed_KD, cfg.speed_n)

    client = carla.Client("127.0.0.1", 2000); client.set_timeout(20.0)
    world = client.get_world(); amap = world.get_map()
    bp = world.get_blueprint_library().filter("vehicle.tesla.model3")[0]
    spawn = amap.get_spawn_points()[1]
    ego = world.try_spawn_actor(bp, spawn)
    if ego is None:
        ego = world.spawn_actor(bp, amap.get_spawn_points()[5])
    print("spawned %s at %s" % (ego.type_id, ego.get_location()))

    def lookahead_waypoints(n=5, step=3.0):
        """n route points ahead -> stand-in for LMDrive's 5-waypoint output."""
        wp = amap.get_waypoint(ego.get_location())
        pts = []
        for _ in range(n):
            nxt = wp.next(step)
            if not nxt:
                break
            wp = nxt[0]; pts.append(wp.transform.location)
        return pts

    print("%5s %6s %6s %6s %5s  %s" %
          ("t(s)", "speed", "steer", "thr", "brk", "loc(x,y)"))
    print("-" * 56)
    t0 = time.time(); last_print = -1
    try:
        while time.time() - t0 < duration:
            tf = ego.get_transform()
            loc = tf.location
            v = ego.get_velocity()
            speed = math.sqrt(v.x**2 + v.y**2 + v.z**2)        # m/s

            pts = lookahead_waypoints()
            if len(pts) >= 2:
                # aim = midpoint of first two waypoints (LMDrive's aim)
                aim = carla.Location((pts[0].x + pts[1].x) / 2,
                                     (pts[0].y + pts[1].y) / 2, loc.z)
                fwd = tf.get_forward_vector()
                to_aim = (aim.x - loc.x, aim.y - loc.y)
                dot = fwd.x * to_aim[0] + fwd.y * to_aim[1]
                cross = fwd.x * to_aim[1] - fwd.y * to_aim[0]
                angle = math.degrees(math.atan2(cross, dot)) / 90.0  # LMDrive norm
            else:
                angle = 0.0

            steer = float(steer_sign) * turn_ctrl.step(angle)
            steer = max(-1.0, min(1.0, steer))

            # longitudinal loop -- identical structure to control_pid()
            desired_speed = target_speed
            brake = (desired_speed < cfg.brake_speed
                     or (speed / max(desired_speed, 1e-5)) > cfg.brake_ratio)
            delta = max(0.0, min(desired_speed - speed, cfg.clip_delta))
            throttle = speed_ctrl.step(delta)
            throttle = max(0.0, min(throttle, cfg.max_throttle))
            throttle = 0.0 if brake else throttle

            ego.apply_control(carla.VehicleControl(
                steer=steer, throttle=throttle, brake=1.0 if brake else 0.0))

            # chase camera so the run is visible in the CARLA window
            spec = world.get_spectator()
            back = tf.get_forward_vector()
            spec.set_transform(carla.Transform(
                carla.Location(loc.x - 6 * back.x, loc.y - 6 * back.y, loc.z + 4),
                carla.Rotation(pitch=-15, yaw=tf.rotation.yaw)))

            tnow = time.time() - t0
            if int(tnow) != last_print:
                last_print = int(tnow)
                print("%5.1f %6.2f %6.2f %6.2f %5d  (%6.1f,%6.1f)" %
                      (tnow, speed, steer, throttle, int(brake), loc.x, loc.y))
            time.sleep(0.05)   # ~20 Hz control
    finally:
        print("destroying ego vehicle...")
        ego.destroy()
        print("DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=25.0)
    ap.add_argument("--target_kmh", type=float, default=22.0)
    ap.add_argument("--steer_sign", type=float, default=1.0,
                    help="flip to -1 if the car steers the wrong way")
    a = ap.parse_args()
    main(a.duration, a.target_kmh, a.steer_sign)
