"""Checks for server.py: Merlin's preprocessing, the input-box geometry, and the API in mock mode.

Run after installing Merlin and the web UI requirements:

    python -m pytest webapp/test_server.py

No model weights are needed; the API test runs the server in mock mode.
"""

import itertools
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server  # noqa: E402


def write_phantom(path, shape=(150, 130, 90), spacing=(0.9, 0.9, 5.0)):
    """HU volume with a dense marker off-centre in every axis, so flips and offsets show."""
    vol = np.full(shape, -1000, dtype=np.int16)
    vol[20:130, 15:115, :] = 40
    vol[100:120, 20:40, 60:72] = 700
    affine = np.diag([-spacing[0], -spacing[1], spacing[2], 1.0])
    affine[:3, 3] = [60.0, 40.0, -200.0]
    nib.save(nib.Nifti1Image(vol, affine), str(path))


def monai_like(vol, target):
    """Independent re-implementation of SpatialPad (symmetric, value 0) + CenterSpatialCrop."""
    pads = [(max(t - n, 0) // 2, max(t - n, 0) - max(t - n, 0) // 2) for n, t in zip(vol.shape, target)]
    padded = np.pad(vol, pads, constant_values=0)
    slices = []
    for n, t in zip(padded.shape, target):
        start = max(n // 2 - t // 2, 0)
        slices.append(slice(start, start + t))
    return padded[tuple(slices)]


def test_offsets_follow_pad_and_crop():
    rng = np.random.default_rng(0)
    for shape in itertools.product((7, 8, 12, 13), (7, 9, 12), (5, 6, 11, 14)):
        vol = rng.random(shape).astype(np.float32) + 0.1
        final = monai_like(vol, (10, 10, 9))
        offset = server.centre_offset(vol.shape, final.shape)
        assert server.offset_matches(vol, final, offset), shape
        assert not server.offset_matches(vol, final, [offset[0] + 1, offset[1], offset[2]])


def test_preprocessing_is_merlins_own(tmp_path):
    from merlin.data.monai_transforms import ImageTransforms

    path = tmp_path / "volume.nii"
    write_phantom(path)
    tensor, ras, _, corners = server.merlin_preprocess(path)
    reference = torch.as_tensor(ImageTransforms({"image": str(path)})["image"]).as_subclass(torch.Tensor).float()
    assert tuple(tensor.shape) == (1, 1, 224, 224, 160)
    assert torch.equal(tensor[0], reference), "the reader's model input differs from Merlin's ImageTransforms"
    assert ras.shape == (224, 224, 160)
    assert corners is not None, "could not locate the model input inside the resampled scan"


def test_input_box_lines_up_with_original(tmp_path):
    """The marker must sit at the same place in the model-input view and in the original view."""
    path = tmp_path / "volume.nii"
    write_phantom(path)
    case = server.Case(tmp_path)
    case.volume = SimpleNamespace(path=path)
    _, lps, _ = case.model_input()  # (Z, Y, X), LPS order, as shown on screen
    data, spacing, _ = case.display_volume()  # (X, Y, Z), LPS order
    z0, z1, y0, y1, x0, x1 = case.outline()
    assert z1 > z0 and y1 > y0 and x1 > x0
    in_input = np.argwhere(lps > 500).mean(axis=0)  # z, y, x
    in_original = np.argwhere(np.asarray(data) > 500).mean(axis=0)  # x, y, z
    for d, lo, mm_original, mm_input, got in (
        (in_original[0], x0, spacing[0], 1.5, in_input[2]),
        (in_original[1], y0, spacing[1], 1.5, in_input[1]),
        (in_original[2], z0, spacing[2], 3.0, in_input[0]),
    ):
        expected = (d + 0.5 - lo) * mm_original / mm_input - 0.5
        assert abs(expected - got) < 1.5, (expected, got)


def test_api_in_mock_mode(tmp_path):
    from fastapi.testclient import TestClient

    path = tmp_path / "volume.nii.gz"
    write_phantom(path)
    engine = server.Engine("cpu", mock=True, report_loader="lowmem", force_report=False)
    engine.load()
    client = TestClient(server.create_app(engine, server.CaseStore(tmp_path)))

    with open(path, "rb") as fh:
        r = client.post("/api/cases", files=[("files", ("volume.nii.gz", fh, "application/octet-stream"))])
    assert r.status_code == 200, r.text
    case_id = r.json()["id"]

    r = client.get(f"/api/cases/{case_id}/crop")
    assert r.status_code == 200 and r.headers["X-Shape"] == "160,224,224"
    assert len(r.content) == 160 * 224 * 224 * 2
    assert client.get(f"/api/cases/{case_id}/original").json()["outline"] is not None
    assert client.get(f"/api/cases/{case_id}/original/coronal/10").status_code == 200

    result = client.post(f"/api/cases/{case_id}/analyze").json()
    assert len(result["phenotypes"]) == 1692 and len(result["five_year"]) == 6
    assert len(result["findings"]) == len(server.load_findings())

    q = client.post(f"/api/cases/{case_id}/query", json={"presence": ["portal venous gas"]}).json()
    assert q["absence"][0]["text"] == "no portal venous gas"

    client.post("/api/report/load")
    for _ in range(50):
        if client.get("/api/status").json()["report"]["state"] == "ready":
            break
        time.sleep(0.1)
    with client.stream("POST", "/api/report", json={"case_id": case_id, "organs": ["liver", "spleen"]}) as r:
        body = "".join(r.iter_text())
    events = [json.loads(line[6:]) for line in body.split("\n\n") if line.startswith("data: ")]
    assert [e["organ"] for e in events if e["type"] == "section"] == ["liver", "spleen"]
    assert events[-1]["type"] == "done"
