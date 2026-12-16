"""notebooks/04_sam2_feasibility.ipynb: standalone SAM 2.1 visual feasibility test. Static checks plus a dry run of the notebook's own code with
STUB torch/sam2/google.colab modules (it proves the notebook's glue code, never SAM 2.1 itself, which has NOT been run)."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "04_sam2_feasibility.ipynb"


def cells():
    return ["".join(c["source"]) for c in json.loads(NB.read_text())["cells"] if c["cell_type"] == "code"]


def test_static_properties():
    flat = "\n".join(cells())
    nb = json.loads(NB.read_text())
    assert all(not c.get("outputs") for c in nb["cells"] if c["cell_type"] == "code")
    assert "github.com/facebookresearch/sam2@" in flat and "2b90b9f5ceec907a1c18123530e92e794ad901a4" in flat and "pip install sam2" not in flat
    assert "SAM2VideoPredictor.from_pretrained" in flat and "propagate_in_video" in flat and "reverse" in flat
    for banned in ("BackgroundSubtractor", "MOG2", "hamstersense", "deeplabcut"):
        assert banned not in flat, banned  # standalone; no silent substitute method
    assert "No other method was used" in flat and "No fallback method was used" in flat
    for need in ("max_memory_allocated", "max_memory_reserved", "total_tracking_s", "files.download", "hs_tap", "T4"):
        assert need in flat + json.dumps(nb["metadata"]), need
    assert "not yet run by the author" in "".join(nb["cells"][0]["source"])


def test_dry_run_with_stub_modules(tmp_path):
    stubs = tmp_path / "stubs"
    (stubs / "google" / "colab").mkdir(parents=True)
    (stubs / "sam2").mkdir()
    (stubs / "google" / "__init__.py").write_text("")
    (stubs / "google" / "colab" / "__init__.py").write_text(textwrap.dedent("""
        class _F:
            uploads = {}
            downloads = []
            def upload(self): return dict(_F.uploads)
            def download(self, p): _F.downloads.append(p)
        files = _F()
        class output:
            cbs = {}
            @staticmethod
            def register_callback(n, f): output.cbs[n] = f
    """))
    (stubs / "torch.py").write_text(textwrap.dedent("""
        import numpy as np, contextlib
        __version__ = "stub"
        class _C:
            def is_available(self): return True
            def get_device_name(self, i): return "Tesla T4 (stub)"
            def get_device_properties(self, i):
                class P: total_memory = 15 * 2**30
                return P()
            def empty_cache(self): pass
            def reset_peak_memory_stats(self): pass
            def max_memory_allocated(self): return 3 * 2**30
            def max_memory_reserved(self): return 4 * 2**30
            def synchronize(self): pass
        cuda = _C()
        @contextlib.contextmanager
        def inference_mode(): yield
        def autocast(*a, **k): return contextlib.nullcontext()
        float16 = "f16"
        class T:
            def __init__(s, a): s.a = np.asarray(a)
            def __getitem__(s, i): return T(s.a[i])
            def __gt__(s, v): return T(s.a > v)
            def cpu(s): return s
            def numpy(s): return s.a
    """))
    (stubs / "sam2" / "__init__.py").write_text("")
    (stubs / "sam2" / "sam2_video_predictor.py").write_text(textwrap.dedent("""
        import numpy as np, cv2, glob, torch
        class SAM2VideoPredictor:
            @classmethod
            def from_pretrained(cls, model_id, **kw): return cls()
            def init_state(self, video_path, offload_video_to_cpu=False):
                fs = sorted(glob.glob(video_path + "/*.jpg")); im = cv2.imread(fs[0]); return {"n": len(fs), "h": im.shape[0], "w": im.shape[1]}
            def add_new_points_or_box(self, st, frame_idx, obj_id, points=None, labels=None): self.pt = points[0]
            def propagate_in_video(self, st, start_frame_idx=None, reverse=False):
                for k in (range(start_frame_idx, -1, -1) if reverse else range(start_frame_idx, st["n"])):
                    m = np.zeros((st["h"], st["w"]), np.float32) - 1
                    if k < st["n"] - 5: cv2.circle(m, (int(self.pt[0]), int(self.pt[1])), 12, 1.0, -1)
                    yield k, [1], torch.T(m[None, None])
    """))
    cs = cells()
    cs[0] = cs[0].replace('[sys.executable, "-m", "pip", "install"', '[sys.executable, "-c", "pass"')
    driver = textwrap.dedent(f"""
        import sys, json, os
        sys.path.insert(0, {str(stubs)!r})
        import numpy as np, cv2, IPython.display as ID
        vw = cv2.VideoWriter("in.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 15, (320, 240))
        for i in range(45):
            f = np.full((240, 320, 3), 120, np.uint8); cv2.circle(f, (100 + i, 120), 14, (50, 90, 160), -1); vw.write(f)
        vw.release()
        from google.colab import files, output
        files.uploads["in.mp4"] = open("in.mp4", "rb").read()
        ID.display = lambda *a, **k: None
        g = {{"__name__": "__main__"}}
        cells = json.loads({json.dumps(cs)!r})
        for k, c in enumerate(cells):
            exec(compile(c, f"cell{{k}}", "exec"), g)
            if k == 3:
                output.cbs["hs_tap"](122, 120)
        r = g["S"]["report"]
        print(json.dumps({{"cov": r["coverage"]["frames_with_mask"], "frames": r["frames"], "gap": r["coverage"]["longest_run_without_mask_frames"],
                          "gpu": r["gpu_memory_mb"]["peak_allocated_by_torch"], "files": sorted(os.listdir("sam2_work")), "dl": files.downloads}}))
    """)
    (tmp_path / "drive.py").write_text(driver)
    r = subprocess.run([sys.executable, "drive.py"], cwd=tmp_path, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": ""})
    assert r.returncode == 0, r.stderr[-1500:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["frames"] == 45 and out["cov"] == 40 and out["gap"] == 5 and out["gpu"] == 3072  # the stub loses the last five frames: reported, not hidden
    assert "hamster_tracked.mp4" in out["files"] and "report.json" in out["files"] and len(out["dl"]) == 2


def test_failure_is_reported_and_stops_without_substitution(tmp_path):
    src = cells()[0]
    ns = {"__name__": "x"}
    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "torch.py").write_text("__version__='s'\nclass _C:\n    def is_available(self): return False\ncuda=_C()\n")
    code = f"import sys; sys.path.insert(0, {str(fake)!r})\n" + src
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode != 0 and "FAILED at GPU check" in (r.stderr + r.stdout)
