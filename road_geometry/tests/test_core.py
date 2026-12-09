"""Kiểm thử phần lõi (CPU, không cần GPU / nerfstudio / dữ liệu PandaSet): bản đồ độ cao, D*, pose, các loss của r13.

    python -m unittest discover -s road_geometry/tests -v        (từ gốc repo; cần numpy, scipy, torch bản CPU)

Mỗi phép thử dựng một cảnh tổng hợp có đáp số giải tích (mặt đất phẳng, camera cao 1,7 m nhìn ngang ...).
"""
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

for _s in (sys.stdout, sys.stderr):          # log tiếng Việt của mã train: console Windows mặc định cp1252
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent / "splatad_tools"
sys.path.insert(0, str(TOOLS))

import ground_probe as gp  # noqa: E402
import splatad_e2 as e2m  # noqa: E402

CAM_H = 1.7          # độ cao camera (m)
FX = FY = 500.0
W_IMG, H_IMG = 640, 480
CX, CY = W_IMG / 2, H_IMG / 2


def c2w_forward(x=0.0, y=0.0, z=CAM_H, yaw_deg=0.0):
    """c2w OpenGL [3, 4] của camera đặt ở (x, y, z), nhìn ngang theo hướng +y world quay yaw (độ, quanh trục z)."""
    a = np.radians(yaw_deg)
    fwd = np.array([-np.sin(a), np.cos(a), 0.0])
    right = np.array([np.cos(a), np.sin(a), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    R = np.stack([right, up, -fwd], 1)           # cột: trục x, y, z của camera OpenGL trong world
    return torch.tensor(np.concatenate([R, [[x], [y], [z]]], 1), dtype=torch.float32)


def viewmat_from_c2w(c2w):
    """Nghịch đảo của ground_probe.c2w_from_viewmat: c2w OpenGL [3, 4] -> viewmat world->camera OpenCV [4, 4]."""
    R = c2w[:3, :3] @ torch.diag(torch.tensor([1.0, -1.0, -1.0]))
    t = c2w[:3, 3]
    vm = torch.eye(4)
    vm[:3, :3] = R.T
    vm[:3, 3] = -R.T @ t
    return vm


def K_tensor():
    return torch.tensor([[FX, 0, CX], [0, FY, CY], [0, 0, 1]], dtype=torch.float32)


def flat_hm(z=0.0, half=60.0, cell=0.5):
    n = int(2 * half / cell)
    return gp.HeightMap(np.full((n, n), z, np.float32), -half, -half, cell, "cpu"), n


def make_cam(c2w):
    return SimpleNamespace(height=torch.tensor(H_IMG), width=torch.tensor(W_IMG), fx=torch.tensor(FX),
                           fy=torch.tensor(FY), cx=torch.tensor(CX), cy=torch.tensor(CY),
                           camera_to_worlds=c2w[None].clone())


def r13_cfg(masks, *extra):
    """cfg đúng như lanecheck/train.sh r13 (đọc cờ từ chính file đó)."""
    return e2m.parse(["--e2-masks", str(masks), *r13_flags().split(), *extra])[0]


def r13_flags():
    import re
    s = (HERE.parent / "lanecheck" / "train.sh").read_text(encoding="utf-8")
    g = {k: re.search(rf'^{k}="([^"]*)"', s, re.M).group(1) for k in ("R1", "EXT", "VC")}
    return f"{g['R1']} {g['EXT']} {g['VC']}"


# ---------------------------------------------------------------------------
class HeightMapAndDstar(unittest.TestCase):
    def test_heightmap_bilinear_plane_and_outside(self):
        cell, x0, y0 = 0.5, -10.0, -20.0
        ny, nx = 80, 40
        xc = x0 + (np.arange(nx) + 0.5) * cell
        yc = y0 + (np.arange(ny) + 0.5) * cell
        Hm = (0.02 * xc[None, :] - 0.03 * yc[:, None] + 1.0).astype(np.float32)
        hm = gp.HeightMap(Hm, x0, y0, cell, "cpu")
        x = torch.tensor([-5.3, 0.0, 4.71])
        y = torch.tensor([-12.2, 3.3, 17.9])
        torch.testing.assert_close(hm(x, y), 0.02 * x - 0.03 * y + 1.0, atol=1e-5, rtol=0)
        self.assertTrue(torch.isnan(hm(torch.tensor([100.0]), torch.tensor([0.0]))).all())

    def test_build_ground_map_ignores_objects_above_ground(self):
        rng = np.random.default_rng(0)
        xy = rng.uniform([-15, -30], [15, 30], size=(150_000, 2))
        z = 0.01 * rng.standard_normal(len(xy))
        car = (np.abs(xy[:, 0] - 5) < 1) & (np.abs(xy[:, 1]) < 2)          # "xe" cao 1,5 m: điểm trên nóc, vẫn có đất quanh
        z = np.where(car & (rng.random(len(xy)) < 0.5), 1.5, z)
        traj = np.stack([np.zeros(61), np.linspace(-30, 30, 61)], 1)
        Hm, x0, y0, info = gp.build_ground_map(np.c_[xy, z], traj)
        hm = gp.HeightMap(Hm, x0, y0, 0.5, "cpu")
        h = hm(torch.tensor([0.0, 5.0, -10.0]), torch.tensor([0.0, 0.0, 20.0]))
        self.assertTrue(torch.isfinite(h).all())
        self.assertLess(float(h.abs().max()), 0.03)                       # phân vị thấp: bỏ nóc xe, gần mặt đất
        self.assertGreater(info["n_cells_final"], 1000)

    def test_ground_depth_matches_closed_form(self):
        hm, _ = flat_hm()
        rays = gp.pixel_rays(K_tensor(), H_IMG, W_IMG, 8, "cpu")
        d = gp.ground_depth(hm, c2w_forward(), rays)
        v = torch.arange(0, H_IMG, 8, dtype=torch.float32) + 0.5
        expect = CAM_H * FY / (v - CY)                                   # độ sâu nơi tia cắt mặt phẳng z = 0
        expect = torch.where((expect > 0.5) & (expect < 80) & (v > CY), expect, torch.full_like(v, float("nan")))
        got = d[:, d.shape[1] // 2]
        ok = torch.isfinite(expect)
        self.assertTrue(torch.isnan(got[~ok]).all(), "tia trên đường chân trời / quá 80 m phải là NaN")
        torch.testing.assert_close(got[ok], expect[ok], rtol=1e-3, atol=1e-3)

    def test_viewmat_roundtrip(self):
        c2w = c2w_forward(3.0, -7.0, 1.9, yaw_deg=37.0)
        torch.testing.assert_close(gp.c2w_from_viewmat(viewmat_from_c2w(c2w)), c2w, atol=1e-5, rtol=0)

    def test_world_frame_gap_and_check(self):
        means = torch.randn(1000, 3)
        ids = torch.cat([torch.zeros(100), torch.full((900,), 5.0)])[:, None]   # 100 hạt động (id < n_actors)
        self.assertEqual(gp.world_frame_gap(means.clone(), means, ids, n_actors=3), 0.0)
        moved = means.clone()
        moved[:100] += 1.0                                                    # dời hạt ĐỘNG: không tính
        self.assertEqual(gp.world_frame_gap(moved, means, ids, n_actors=3), 0.0)
        moved[500] += torch.tensor([0.0, 0.05, 0.0])                         # dời hạt tĩnh 5 cm
        self.assertAlmostEqual(gp.world_frame_gap(moved, means, ids, n_actors=3), 0.05, places=5)
        self.assertEqual(gp.world_frame_gap(means[:10], means, ids, 3), float("inf"))
        gp.check_world_frame(0.005, "test")
        with self.assertRaises(RuntimeError):
            gp.check_world_frame(0.05, "test")

    def test_gaussian_geometry_flat_disc_below_camera(self):
        c2w = c2w_forward()
        vm = viewmat_from_c2w(c2w)
        means = torch.tensor([[0.0, 5.0, 0.0]])                              # trên mặt đất, trước camera 5 m
        scales = torch.tensor([[0.2, 0.2, 0.001]])                            # dẹt, trục mỏng = z world
        n_c, dist, z, flat = gp.gaussian_geometry(means, torch.tensor([[1.0, 0, 0, 0]]), scales, vm)
        n_w = n_c[0] @ vm[:3, :3]                                             # về world
        torch.testing.assert_close(n_w, torch.tensor([0.0, 0.0, 1.0]), atol=1e-5, rtol=0)   # hướng lên, về phía camera
        self.assertAlmostEqual(float(dist[0]), -CAM_H, places=4)             # mặt phẳng cách camera 1,7 m
        self.assertAlmostEqual(float(z[0]), 5.0, places=4)
        self.assertGreater(float(flat[0]), 0.99)

    def test_quat_to_rotmat_orthonormal(self):
        R = gp.quat_to_rotmat(torch.randn(64, 4))
        torch.testing.assert_close(R @ R.transpose(1, 2), torch.eye(3).expand(64, 3, 3), atol=1e-5, rtol=0)


# ---------------------------------------------------------------------------
class LossesR13(unittest.TestCase):
    def test_depth_log_l1(self):
        g = torch.full((16, 16), 10.0)
        v = torch.ones(16, 16, dtype=torch.bool)
        loss, st = e2m.depth_log_l1(g.clone(), g, v)
        self.assertAlmostEqual(float(loss), 0.0, places=6)
        loss, st = e2m.depth_log_l1(2 * g, g, v)
        self.assertAlmostEqual(float(loss), float(np.log(2)), places=5)
        self.assertEqual(st["far"], 1.0)
        self.assertIsNone(e2m.depth_log_l1(g, g, torch.zeros_like(v))[0])      # < 64 pixel hợp lệ

    def test_vc_one_sided_only_penalises_far(self):
        g = torch.full((16, 16), 10.0)
        v = torch.ones(16, 16, dtype=torch.bool)
        acc = torch.ones(16, 16)
        for ed in (5.0, 10.0, 10.4):                                         # gần hơn / bằng / trong lề 5%: không phạt
            self.assertAlmostEqual(float(e2m.vc_one_sided(torch.full_like(g, ed), acc, g, v, 0.05, 0.05)[0]), 0.0, places=6)
        loss, st = e2m.vc_one_sided(torch.full_like(g, 20.0), acc, g, v, 0.05, 0.05)
        self.assertAlmostEqual(float(loss), float(np.log(2) - np.log(1.05)), places=5)
        self.assertEqual(st["far15"], 1.0)
        self.assertIsNone(e2m.vc_one_sided(g * 2, torch.zeros_like(acc), g, v, 0.05, 0.05)[0])   # độ đục thấp: bỏ

    def test_extent_term_two_largest_axes(self):
        cfg = SimpleNamespace(e3_extent_max=0.10)
        small = torch.log(torch.tensor([[0.001, 0.05, 0.09]]))
        self.assertEqual(float(e2m.extent_term(small, cfg)), 0.0)
        big = torch.log(torch.tensor([[0.5, 0.001, 0.2]]))                  # thứ tự trục bất kỳ
        expect = (np.log(0.2) - np.log(0.1) + np.log(0.5) - np.log(0.1)) / 2
        self.assertAlmostEqual(float(e2m.extent_term(big, cfg)), expect, places=5)
        thin_long = torch.log(torch.tensor([[0.5, 0.001, 0.001]]))         # chỉ 1 trục lớn vượt
        self.assertAlmostEqual(float(e2m.extent_term(thin_long, cfg)), (np.log(0.5) - np.log(0.1)) / 2, places=5)

    def test_resize_target_keeps_only_fully_valid(self):
        d = torch.full((10, 10), 5.0)
        v = torch.ones(10, 10, dtype=torch.bool)
        v[:, 5:] = False
        d[:, 5:] = float("nan")
        d2, v2 = e2m.resize_target(d, v, 40, 40)
        self.assertEqual(d2.shape, (40, 40))
        self.assertTrue(v2[:, :18].all() and not v2[:, 20:].any())
        torch.testing.assert_close(d2[v2], torch.full_like(d2[v2], 5.0))

    def test_block_rays_centres(self):
        r = e2m.block_rays(K_tensor(), H_IMG, W_IMG, 4, "cpu")
        self.assertEqual(r.shape, (H_IMG // 4, W_IMG // 4, 3))
        self.assertAlmostEqual(float(r[0, 0, 0]), (2 - CX) / FX, places=6)     # tâm khối 4x4 đầu: pixel (2, 2)

    def test_vc_lateral_perpendicular_horizontal(self):
        c2w = c2w_forward(yaw_deg=30)
        vel = torch.tensor([-np.sin(np.radians(30)), np.cos(np.radians(30)), 0.0], dtype=torch.float32) * 10
        lat = e2m.vc_lateral(c2w, vel)
        self.assertAlmostEqual(float(lat.norm()), 1.0, places=5)
        self.assertAlmostEqual(float(lat @ vel), 0.0, places=4)
        self.assertAlmostEqual(float(lat[2]), 0.0, places=6)
        lat0 = e2m.vc_lateral(c2w, None)                                      # không có vận tốc: theo trục camera
        self.assertAlmostEqual(abs(float(lat0 @ c2w[:3, 0])), 1.0, places=5)

    def test_vc_target_flat_road(self):
        hm, n = flat_hm()
        road = np.zeros((n, n), np.float32)
        road[:, : n // 2] = 1                                                 # ô đường: x < 0
        road_map = gp.HeightMap(road, -60, -60, 0.5, "cpu")
        dstar, valid = e2m.vc_target(hm, road_map, K_tensor(), H_IMG, W_IMG, c2w_forward(), 2, 0.5, 30.0)
        self.assertEqual(dstar.shape, (H_IMG, W_IMG))
        self.assertTrue(valid[:, : W_IMG // 2 - 4].any())
        self.assertFalse(valid[:, W_IMG // 2 + 4:].any(), "nửa phải nhìn ô không phải đường")
        v = torch.arange(H_IMG, dtype=torch.float32) + 0.5
        col = valid[:, 100]
        torch.testing.assert_close(dstar[col, 100], (CAM_H * FY / (v - CY))[col], rtol=2e-2, atol=0)


# ---------------------------------------------------------------------------
class CliAndConsistency(unittest.TestCase):
    def test_r13_flags_identical_in_train_sh_paper_run_readme(self):
        import re
        train = r13_flags().split()
        s = (HERE.parent / "server" / "paper_run.py").read_text(encoding="utf-8")
        g = {k: re.search(rf'^{k} = "([^"]*)"', s, re.M).group(1) for k in ("_R1", "_EXT", "_VC")}
        self.assertEqual(train, f"{g['_R1']} {g['_EXT']} {g['_VC']}".split())
        readme = (HERE.parents[1] / "README.md").read_text(encoding="utf-8")
        flags = " ".join(re.findall(r"^\| [DIGWV +]+ \| `([^`]*)` \|", readme, re.M)).split()
        self.assertEqual(sorted(flags), sorted(train), "bảng cờ trong README.md lệch lanecheck/train.sh")

    def test_parse_r13_values_and_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = r13_cfg(Path(d) / "m.npz")
        self.assertTrue(cfg.depth_loss and cfg.drop_ug_init)
        self.assertEqual((cfg.e3_flat, cfg.e3_normal, cfg.e3_extent, cfg.vc), (0.1, 0.1, 0.1, 0.1))
        self.assertEqual((cfg.e3_band, cfg.e3_floor, cfg.e3_extent_max), (0.3, 0.003, 0.10))
        self.assertEqual((cfg.vc_min, cfg.vc_max, cfg.vc_margin, cfg.vc_down, cfg.vc_every), (0.5, 2.0, 0.05, 4, 1))
        self.assertEqual((cfg.dstar_pose, cfg.dstar_offset, cfg.vc_seed), ("viewmat", True, 0))
        old = e2m.parse(["--e2-masks", "m", "--e2-dstar-pose", "c2w", "--e2-dstar-offset", "False", "--vc-seed", "-1"])[0]
        self.assertEqual((old.dstar_pose, old.dstar_offset, old.vc_seed), ("c2w", False, -1))

    def test_parse_splits_train_command_and_requires_masks(self):
        cfg, rest = e2m.parse(["--e2-masks", "m.npz", "--", "splatad", "--max-num-iterations", "5"])
        self.assertEqual(rest, ["splatad", "--max-num-iterations", "5"])
        err, sys.stderr = sys.stderr, io.StringIO()
        try:
            with self.assertRaises(SystemExit):
                e2m.parse(["--vc", "0.1"])
            self.assertIn("--e2-masks", sys.stderr.getvalue())
        finally:
            sys.stderr = err


    def test_kaggle_notebook_matches_repo(self):
        """notebooks/05_splatad_r13_084_kaggle.ipynb phải được sinh từ đúng mã + mask hiện tại (build_r13_kaggle.py)."""
        import base64
        import hashlib
        import importlib.util
        spec = importlib.util.spec_from_file_location("build_nb", HERE.parent / "notebooks" / "build_r13_kaggle.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        text = mod.build()
        self.assertEqual(mod.OUT.read_text(encoding="utf-8").replace("\r\n", "\n"), text,
                         "notebook Kaggle lệch mã hiện tại: python road_geometry/notebooks/build_r13_kaggle.py")
        cells = ["".join(c["source"]) for c in json.loads(text)["cells"] if c["cell_type"] == "code"]
        files = {c.split("\n", 1)[0].rsplit("/", 1)[1]: c.split("\n", 1)[1] for c in cells if c.startswith("%%writefile")}
        self.assertEqual(files["splatad_e2.py"], (TOOLS / "splatad_e2.py").read_text(encoding="utf-8"))
        self.assertIn("lane_depth_check.py", files)
        q3 = "'" * 3
        mask = next(c for c in cells if "MASK_B64 = " + q3 in c).split(q3)[1]
        self.assertEqual(hashlib.sha256(base64.b64decode(mask)).hexdigest(),
                         hashlib.sha256((HERE.parent / "assets" / "road_masks_084.npz").read_bytes()).hexdigest())
        cfg = next(c for c in cells if c.startswith("import os"))
        r1 = r13_flags().split(" --e3-extent ")[0]
        self.assertIn(f'R1 = "{r1}"', cfg)


# ---------------------------------------------------------------------------
class SyntheticScene(unittest.TestCase):
    """Cảnh tổng hợp: mặt đất z = 0 (lidar nhiễu 1 cm), 1 camera trước nhìn dọc +y, mask đường phủ cả ảnh."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1)
        xy = rng.uniform([-20, -10], [20, 60], size=(200_000, 2))
        cls.pts = np.c_[xy, 0.01 * rng.standard_normal(len(xy))].astype(np.float32)
        cls.origins = np.stack([np.zeros(20), np.linspace(-5, 50, 20), np.full(20, 1.8)], 1).astype(np.float32)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.masks = Path(cls.tmp.name) / "road_masks.npz"
        np.savez_compressed(cls.masks, front_camera__00=np.ones((H_IMG // 4, W_IMG // 4), bool))
        cls.cfg = r13_cfg(cls.masks, "--e2-out", str(Path(cls.tmp.name) / "log"))
        cls.prior = e2m.GroundPrior(cls.pts, cls.origins, cell=0.5)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def new_e2(self):
        e2 = e2m.E2(self.cfg, self.prior)
        e2.set_cameras(["camera/front_camera/00.jpg"], [make_cam(c2w_forward())])
        return e2

    def test_ground_prior_and_filter_close_points(self):
        self.assertAlmostEqual(self.prior.info["lidar_height_above_ground_m_p50"], 1.8, delta=0.03)
        head = torch.tensor([[0.0, 0.0, -5.0, 0, 0, 0]])                     # điểm lidar thật: không đụng tới
        close = torch.tensor([[0.0, 10.0, -2.0, 0, 0, 0], [0.0, 10.0, 0.5, 0, 0, 0], [50.0, 10.0, -2.0, 0, 0, 0],
                              [500.0, 10.0, -2.0, 0, 0, 0]])                # 50 m: ngoài vùng lidar, trong vùng nới 60 m
        new, n = e2m.filter_close_points(torch.cat([head, close]), 4, self.prior.hm_full, margin=0.5)
        self.assertEqual(n, 2)                                                # ngoài bản đồ nới (500 m): giữ nguyên
        self.assertEqual(new.shape[0], 3)
        self.assertEqual(float(new[0, 2]), -5.0)

    def test_target_cache_and_viewmat(self):
        e2 = self.new_e2()
        d1, v1 = e2.target(0, "cpu")
        self.assertTrue(v1.any())
        vm = viewmat_from_c2w(c2w_forward())
        d2, _ = e2.target(0, "cpu", vm)                                       # cùng pose: kết quả như c2w dataset
        torch.testing.assert_close(d1.float(), d2.float(), equal_nan=True, atol=2e-2, rtol=1e-3)
        moved = viewmat_from_c2w(c2w_forward(z=CAM_H + 0.2))                  # camera cao hơn 20 cm: phải tính lại
        d3, v3 = e2.target(0, "cpu", moved)
        both = v1 & v3
        self.assertGreater(float((d3.float()[both] / d1.float()[both]).median()), 1.05)

    def test_road_prior_offset_select_and_saved_roundtrip(self):
        e2 = self.new_e2()
        rp = e2m.build_road_prior(e2, self.prior, self.pts, self.cfg, "cpu")
        self.assertGreater(rp.info["n_road_cells"], 50)
        self.assertGreater(rp.info["map_offset_cm"], 0.0)                     # bản đồ phân vị 10% thấp hơn lidar
        self.assertLess(rp.info["map_offset_cm"], 3.0)
        fin = np.isfinite(self.prior.Hm)                                      # bản đồ RoadPrior = GroundPrior + offset
        np.testing.assert_allclose(rp.Hm[fin] - self.prior.Hm[fin], rp.info["map_offset_cm"] / 100, atol=1e-5)
        e2.road = rp
        self.assertIs(e2.dstar_map("cpu"), rp.hm)                             # --e2-dstar-offset True
        e2.cfg = SimpleNamespace(**{**vars(self.cfg), "dstar_offset": False})
        self.assertIs(e2.dstar_map("cpu"), self.prior.hm)
        e2.cfg = self.cfg

        yy, xx = np.nonzero(rp.road)
        x = float(rp.x0 + (xx[len(xx) // 2] + 0.5) * rp.cell)
        y = float(rp.y0 + (yy[len(yy) // 2] + 0.5) * rp.cell)
        means = torch.tensor([[x, y, 0.0], [x, y, 0.25], [x, y, 0.5], [x, y, -2.0], [x, y, 0.0]])
        ids = torch.tensor([10.0, 10.0, 10.0, 10.0, 0.0])                    # hạt cuối là hạt động (n_actors = 3)
        self.assertEqual(rp.select(means, ids, 3, 0.3).tolist(), [True, True, False, False, False])
        on, dz = rp.on_road(means, ids, 3)
        self.assertEqual(on.tolist(), [True, True, True, True, False])
        self.assertAlmostEqual(float(dz[3]), -2.0 - float(rp.hm(torch.tensor([x]), torch.tensor([y]))[0]), places=4)

        p = Path(self.tmp.name) / "road_prior.npz"
        rp.save(p, {"cam_traj": np.zeros((1, 3), np.float32)})
        rp2 = e2m.load_road_prior(p)
        np.testing.assert_array_equal(rp2.road, rp.road)
        np.testing.assert_allclose(rp2.Hm, rp.Hm)
        self.assertEqual(rp2.info["n_road_cells"], rp.info["n_road_cells"])

    def test_e3_loss_sets_and_gradients(self):
        e2 = self.new_e2()
        e2.road = e2m.build_road_prior(e2, self.prior, self.pts, self.cfg, "cpu")
        rp = e2.road
        yy, xx = np.nonzero(rp.road)
        k = np.random.default_rng(0).choice(len(xx), 400)
        x = torch.tensor(rp.x0 + (xx[k] + 0.5) * rp.cell, dtype=torch.float32)
        y = torch.tensor(rp.y0 + (yy[k] + 0.5) * rp.cell, dtype=torch.float32)
        h = rp.hm(x, y)
        z = h + torch.cat([torch.zeros(200), torch.full((100,), -1.0), torch.full((100,), 1.0)])   # dải / sâu / cao
        means = torch.stack([x, y, z], 1)
        log_scales = torch.log(torch.tensor([0.3, 0.2, 0.001])).expand(400, 3).clone().requires_grad_(True)
        quats = torch.tensor([1.0, 0, 0, 0]).expand(400, 4).clone().requires_grad_(True)   # trục mỏng = z: nằm ngang
        ids = torch.full((400, 1), 10.0)
        out = e2.e3_loss(means, log_scales, quats, ids, 3, step=5000)
        self.assertEqual(set(out), {"e3_flat_loss", "e3_normal_loss", "e3_extent_loss"})
        self.assertLess(out["e3_normal_loss"].item(), 1e-3)                  # hạt nằm ngang trên đường phẳng
        self.assertEqual(e2.e3_last["e3_n_road"], 200)                        # loss hình học: chỉ dải ±0,3 m
        self.assertEqual(e2.e3_last["e3_smax_n"], 300)                        # loss độ rộng: dải + mọi hạt bên dưới
        sum(out.values()).backward()
        g = log_scales.grad
        self.assertTrue((g[:300].abs().sum(1) > 0).all())                     # dải + dưới đất đều có đạo hàm
        self.assertTrue((g[300:] == 0).all())                                 # hạt cao hơn dải: không bị phạt
        self.assertEqual(e2.e3_loss(means, log_scales, quats, ids, 3, step=10), {})   # trước --e2-start

    def test_depth_loss_ramp_and_log(self):
        e2 = self.new_e2()
        dstar, valid = e2.target(0, "cpu")
        d, v = e2m.resize_target(dstar.float(), valid, H_IMG, W_IMG)
        pred = torch.where(v, d * 1.5, torch.full_like(d, 50.0))[..., None]
        self.assertIsNone(e2.depth_loss(pred, 0, step=10))                    # trước --e2-start: tắt
        l = e2.depth_loss(pred, 0, step=1499)                                 # giữa lịch tăng: λ · 0,5
        self.assertAlmostEqual(float(l), 0.1 * 0.5 * float(np.log(1.5)), delta=2e-3)
        self.assertEqual(e2.vm_missing, 1)                                    # mặc định viewmat, không truyền vm (bước 10 thoát sớm)

    def test_flush_writes_log_and_aborts_on_vc_failures(self):
        e2 = self.new_e2()
        e2.vc_log.update(n=10, loss=1.0, fail=0)
        e2.flush(500)
        log = Path(self.cfg.out) / "e2_log.jsonl"
        row = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual((row["step"], row["vc_n"]), (500, 10))
        e2.vc_log.update(n=10, fail=10)
        e2.vc_err = "RuntimeError: thử"
        with self.assertRaises(RuntimeError):
            e2.flush(1000)
        self.assertEqual(json.loads(log.read_text(encoding="utf-8").splitlines()[-1])["vc_fail"], 10)   # ghi log trước khi dừng


if __name__ == "__main__":
    unittest.main()
