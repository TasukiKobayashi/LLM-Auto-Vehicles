"""
Capture one synchronized frame from the live CARLA server using LMDrive's
sensor rig (4 cameras + LiDAR) and save the raw arrays to demo/captured/.

Runs in a Python 3.7 env (the carla 0.9.10 egg is py3.7). The saved arrays are
consumed by run_vision_encoder.py (py3.8 + torch) -- decoupled because the
carla client and the torch model can't share one interpreter here.
"""
import sys, os, queue, math
import numpy as np

EGG = r"E:/Minicar/Carla/CARLA_0.9.10.1/WindowsNoEditor/PythonAPI/carla/dist/carla-0.9.10-py3.7-win-amd64.egg"
sys.path.append(EGG)
import carla

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captured")
os.makedirs(OUT, exist_ok=True)


def cam_bp(world, w, h, fov):
    bp = world.get_blueprint_library().find("sensor.camera.rgb")
    bp.set_attribute("image_size_x", str(w)); bp.set_attribute("image_size_y", str(h))
    bp.set_attribute("fov", str(fov)); return bp


def to_rgb(img):
    a = np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)
    return a[:, :, :3][:, :, ::-1].copy()


def main():
    client = carla.Client("127.0.0.1", 2000); client.set_timeout(20.0)
    world = client.get_world(); orig = world.get_settings()
    sensors, ego = [], None
    try:
        s = world.get_settings(); s.synchronous_mode = True; s.fixed_delta_seconds = 0.05
        world.apply_settings(s)
        bp = world.get_blueprint_library().filter("vehicle.tesla.model3")[0]
        ego = world.spawn_actor(bp, world.get_map().get_spawn_points()[1])

        specs = {
            "rgb_front": (cam_bp(world, 800, 600, 100), carla.Transform(carla.Location(1.3, 0, 2.3))),
            "rgb_left":  (cam_bp(world, 400, 300, 100), carla.Transform(carla.Location(1.3, 0, 2.3), carla.Rotation(yaw=-60))),
            "rgb_right": (cam_bp(world, 400, 300, 100), carla.Transform(carla.Location(1.3, 0, 2.3), carla.Rotation(yaw=60))),
            "rgb_rear":  (cam_bp(world, 400, 300, 100), carla.Transform(carla.Location(-1.3, 0, 2.3), carla.Rotation(yaw=180))),
        }
        lbp = world.get_blueprint_library().find("sensor.lidar.ray_cast")
        for k, v in {"channels": "64", "range": "85", "points_per_second": "600000",
                     "rotation_frequency": "20"}.items():
            lbp.set_attribute(k, v)
        specs["lidar"] = (lbp, carla.Transform(carla.Location(1.3, 0, 2.5), carla.Rotation(yaw=-90)))

        qs = {}
        for name, (b, tf) in specs.items():
            sen = world.spawn_actor(b, tf, attach_to=ego)
            q = queue.Queue(); sen.listen(q.put); qs[name] = q; sensors.append(sen)

        print("warming up...")
        for _ in range(20):
            world.tick()
        # drive forward a few seconds so the encoder sees motion (non-zero speed)
        print("driving forward to build up speed...")
        for _ in range(50):
            ego.apply_control(carla.VehicleControl(throttle=0.6, steer=0.0))
            world.tick()
        frame = world.tick()
        data = {}
        for name, q in qs.items():
            while True:
                d = q.get(timeout=5.0)
                if d.frame == frame:
                    data[name] = d; break

        for cam in ("rgb_front", "rgb_left", "rgb_right", "rgb_rear"):
            np.save(os.path.join(OUT, cam + ".npy"), to_rgb(data[cam]))
        lidar = np.frombuffer(data["lidar"].raw_data, np.float32).reshape(-1, 4)
        np.save(os.path.join(OUT, "lidar.npy"), lidar)
        v = ego.get_velocity(); speed = math.sqrt(v.x**2 + v.y**2 + v.z**2)
        with open(os.path.join(OUT, "meta.txt"), "w") as f:
            f.write("%f\n" % speed)
        print("CAPTURE_OK frame=%d speed=%.2f lidar_pts=%d -> %s" %
              (frame, speed, len(lidar), OUT))
    finally:
        for s in sensors:
            s.destroy()
        if ego is not None:
            ego.destroy()
        world.apply_settings(orig)
        print("cleaned up, restored async mode")


if __name__ == "__main__":
    main()
