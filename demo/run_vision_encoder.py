"""
Run the REAL LMDrive vision encoder (Memfuser) on a CARLA frame captured by
carla_capture.py, loading the actual pretrained checkpoint
(vision-encoder-r50.pth.tar -- 888 tensors, strict match).

This is the exact frozen encoder LMDrive feeds into its Q-Former + 7B LLM.
The 7B LLM is omitted (won't fit in 4GB VRAM); this is the genuine perception
stage of LMDrive running on real CARLA sensor data. CPU inference (py3.8).
"""
import sys, os, types, math
import numpy as np

import torch
torch.nn.Module.cuda = lambda self, *a, **k: self     # CPU-only no-op
torch.Tensor.cuda = lambda self, *a, **k: self
# torch_scatter is genuinely used by the LiDAR PointPillar backbone (installed)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "vision_encoder"))
from PIL import Image
from torchvision import transforms
from timm.models import create_model

HERE = os.path.dirname(os.path.abspath(__file__))
CAP = os.path.join(HERE, "captured")
CKPT = os.path.join(HERE, "ckpts", "vision-encoder-r50.pth.tar")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Resize2FixedSize:
    def __init__(self, size): self.size = size
    def __call__(self, img): return img.resize(self.size)


def tfm(input_size, need_scale=True):
    tfl = []
    if need_scale:
        sizes = {112: (170, 128), 128: (195, 146), 224: (341, 256), 256: (288, 288)}
        tfl.append(Resize2FixedSize(sizes[input_size]))
    tfl += [transforms.CenterCrop(input_size), transforms.ToTensor(),
            transforms.Normalize(mean=torch.tensor(MEAN), std=torch.tensor(STD))]
    return transforms.Compose(tfl)


def rotate_lidar(lidar, angle):
    r = np.deg2rad(angle)
    return lidar @ [[np.cos(r), np.sin(r), 0, 0], [-np.sin(r), np.cos(r), 0, 0],
                    [0, 0, 1, 0], [0, 0, 0, 1]]


def lidar_to_raw_features(lidar):
    idx = (lidar[:, 0] > -1.2) & (lidar[:, 0] < 1.2) & (lidar[:, 1] > -1.2) & (lidar[:, 1] < 1.2)
    lidar = np.delete(lidar, np.argwhere(idx), axis=0)
    i = np.arange(len(lidar)); np.random.shuffle(i); lidar = lidar[i]
    out = np.zeros((40000, 4), dtype=np.float32)
    n = min(40000, len(lidar)); out[:n, :4] = lidar[:n]
    out[np.isinf(out)] = 0; out[np.isnan(out)] = 0
    return rotate_lidar(out, -90).astype(np.float32), n


def main():
    if not os.path.exists(os.path.join(CAP, "rgb_front.npy")):
        sys.exit("No captured frame. Run carla_capture.py (py3.7) first.")
    ld = lambda n: np.load(os.path.join(CAP, n))
    front = ld("rgb_front.npy")
    Image.fromarray(front).save(os.path.join(HERE, "vision_encoder_front_view.png"))
    center = np.array(Image.fromarray(front).resize((800, 600)))
    speed = float(open(os.path.join(CAP, "meta.txt")).read().strip())

    t_front, t_side, t_center = tfm(224), tfm(128), tfm(128, need_scale=False)
    prep = lambda a, t: t(Image.fromarray(a)).unsqueeze(0).float()
    lidar_proc, npts = lidar_to_raw_features(ld("lidar.npy"))

    sample = {
        "rgb_front":  prep(front, t_front),
        "rgb_left":   prep(ld("rgb_left.npy"), t_side),
        "rgb_right":  prep(ld("rgb_right.npy"), t_side),
        "rgb_rear":   prep(ld("rgb_rear.npy"), t_side),
        "rgb_center": prep(center, t_center),
        "lidar":      torch.from_numpy(lidar_proc).float().unsqueeze(0),
        "num_points": torch.tensor([npts]).unsqueeze(0),
        "velocity":   torch.tensor([speed]).view(1, 1).float(),
        "target_point": torch.tensor([[0.0, -6.0]]).float(),
    }

    print("loading LMDrive vision encoder + checkpoint...")
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if "state_dict" in ck else ck
    feat_model = create_model("memfuser_baseline_e1d3_return_feature").eval()
    feat_model.load_state_dict(sd, strict=True)
    head_model = create_model("memfuser_baseline_e1d3").eval()
    head_model.load_state_dict(sd, strict=True)

    print("running encoder on the real CARLA frame (CPU)...")
    with torch.no_grad():
        tokens = feat_model(sample)
        traffic, waypoints, tl_state, stop_sign, _ = head_model(sample)

    sm = torch.nn.functional.softmax
    wp = waypoints[0].numpy()
    print("\n================= LMDrive vision encoder output =================")
    print("ego speed: %.2f m/s | lidar points kept: %d" % (speed, npts))
    print("visual token tensor (-> Q-Former -> 7B LLM): shape %s" % (tuple(tokens.shape),))
    print("   = %d tokens/frame x %d-dim  (100 scene + 1 traffic-light + 5 waypoint)"
          % (tokens.shape[1], tokens.shape[2]))
    print("   value stats: mean %.3f  std %.3f  min %.3f  max %.3f"
          % (tokens.mean(), tokens.std(), tokens.min(), tokens.max()))
    print("\n--- decoded predictions from the same weights ---")
    print("traffic light:  red %.0f%%  / green %.0f%%"
          % (100 * sm(tl_state, 1)[0, 0], 100 * sm(tl_state, 1)[0, 1]))
    print("stop sign:      none %.0f%% / stop %.0f%%"
          % (100 * sm(stop_sign, 1)[0, 0], 100 * sm(stop_sign, 1)[0, 1]))
    print("predicted future waypoints (ego frame, meters):")
    for i, (x, y) in enumerate(wp):
        print("   wp%d: (%6.2f, %6.2f)" % (i + 1, x, y))
    print("================================================================")
    print("saved the front view the model saw -> demo/vision_encoder_front_view.png")


if __name__ == "__main__":
    main()
