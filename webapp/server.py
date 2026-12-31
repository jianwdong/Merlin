"""Drag-and-drop web front end for Merlin, Stanford's 3D abdominal CT vision-language model.

    python webapp/server.py                 # loads the models, serves http://127.0.0.1:7862
    python webapp/server.py --mock          # real conversion and preprocessing, made-up scores

Uploads (DICOM, zip, NIfTI, JPEG/PNG stacks) are converted to a CT volume in HU and run
through Merlin's own preprocessing (merlin.data.monai_transforms.ImageTransforms). The
page then shows zero-shot findings, phenotype and five-year disease probabilities, and
can stream an organ-by-organ report from Merlin's report-generation model. Nothing leaves
the machine running this server.
"""

from __future__ import annotations

import os

# Let operations that Apple's MPS backend lacks (some 3D pooling ops) fall back to the CPU.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# Without this, Transformers downloads a second, converted copy of Clinical-Longformer in the background.
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

import argparse  # noqa: E402
import atexit  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import queue  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import uuid  # noqa: E402
from collections import OrderedDict  # noqa: E402
from pathlib import Path  # noqa: E402

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import FileResponse, Response, StreamingResponse  # noqa: E402
from starlette.concurrency import run_in_threadpool  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from convert import ConversionError, InputFile, JpegOptions, build_volume, expand_zips  # noqa: E402

STATIC_DIR = HERE / "static"
FINDINGS_FILE = HERE / "findings.json"
PHENOTYPES_FILE = HERE.parent / "documentation" / "phenotypes.csv"
MAX_CASES = 4
MAX_UPLOAD_FILES = 20000

# Model input, from merlin/data/monai_transforms.py: RAS, 1.5 x 1.5 x 3 mm, HU -1000..1000 -> 0..1,
# padded (with 0, i.e. -1000 HU) and centre-cropped to 224 x 224 x 160.
INPUT_SHAPE = (224, 224, 160)
INPUT_SPACING = (1.5, 1.5, 3.0)
HU_MIN, HU_MAX = -1000.0, 1000.0

# Output order of the five-year model, as labelled in documentation/demo.py.
FIVE_YEAR = [
    ("CVD", "Cardiovascular disease"),
    ("IHD", "Ischemic heart disease"),
    ("HTN", "Hypertension"),
    ("DM", "Diabetes mellitus"),
    ("CKD", "Chronic kidney disease"),
    ("OST", "Osteoporosis"),
]

# Report sections: the prompt key used in documentation/report_generation_demo.py, and a label.
ORGANS = [
    ("lower thorax", "Lower thorax"),
    ("liver", "Liver and biliary tree"),
    ("gallbladder", "Gallbladder"),
    ("spleen", "Spleen"),
    ("pancreas", "Pancreas"),
    ("adrenal glands", "Adrenal glands"),
    ("kidneys", "Kidneys and ureters"),
    ("bowel", "Gastrointestinal tract"),
    ("peritoneum", "Peritoneal cavity"),
    ("pelvic", "Pelvic organs"),
    ("circulatory", "Vasculature"),
    ("lymph nodes", "Lymph nodes"),
    ("musculoskeletal", "Musculoskeletal"),
]
REPORT_LLM = "StanfordAIMI/RadLLaMA-7b"
REPORT_EOS = [48134]  # EosListStoppingCriteria default in report_generation_demo.py
REPORT_MIN_RAM_GB = 24


# --------------------------------------------------------------------------------------
# Static data


def load_findings():
    data = json.loads(FINDINGS_FILE.read_text())
    out = []
    for f in data["findings"]:
        presence = [p.strip() for p in f.get("presence", []) if p.strip()]
        absence = [p.strip() for p in f.get("absence", []) if p.strip()]
        if f.get("name") and presence and absence:
            out.append({"name": f["name"], "group": f.get("group", ""), "presence": presence, "absence": absence})
    return out


def load_phenotypes():
    if not PHENOTYPES_FILE.exists():
        return [(str(i), f"Phenotype {i}") for i in range(1692)]
    with open(PHENOTYPES_FILE, newline="") as fh:
        return [(row["phecode"], row["phecode_str"]) for row in csv.DictReader(fh)]


def total_ram_gb():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    except (ValueError, OSError, AttributeError):
        return None


# --------------------------------------------------------------------------------------
# Models


def skip_activation_checkpointing():
    """Merlin's image encoder wraps each ResNet stage in torch.utils.checkpoint, a training-time
    memory saver. At inference it only adds overhead and warnings (newer PyTorch versions ask for
    an explicit use_reentrant argument), so call the stages directly. The result is identical."""
    from merlin.models import i3res

    class _Direct:
        @staticmethod
        def checkpoint(function, *args, **kwargs):
            return function(*args)

    i3res.checkpoint = _Direct


def skip_imagenet_download():
    """Merlin builds its image encoder from torchvision's ImageNet ResNet-152, then overwrites every
    weight from its own checkpoint (both loads are strict). Build the same network without
    downloading the ImageNet weights. The loaded model is identical."""
    import torchvision

    build = torchvision.models.resnet152
    torchvision.models.resnet152 = lambda *args, **kwargs: build(weights=None)


def link_checkpoint(name):
    """Keep one copy of Merlin's checkpoints, in the Hugging Face cache (HF_HUB_CACHE, by default
    ~/.cache/huggingface/hub), like every other model. Merlin's loader looks in
    merlin/models/checkpoints and downloads there if the file is missing, so put a link there.
    Returns the path Merlin loads."""
    from huggingface_hub import hf_hub_download
    from merlin.models import load as merlin_load

    path = Path(merlin_load.__file__).resolve().parent / "checkpoints" / name
    if path.exists() and not path.is_symlink():
        return path  # a real file from an earlier version of the reader or from Merlin itself
    cached = hf_hub_download(merlin_load.REPO_ID, name)
    path.parent.mkdir(exist_ok=True)
    path.unlink(missing_ok=True)
    path.symlink_to(cached)
    return path


def pick_device(requested):
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Engine:
    """Holds Merlin's models and runs one computation at a time.

    * core: Merlin() — image encoder (contrastive embedding + 1,692 phenotype logits) and the
      Clinical-Longformer text encoder used for zero-shot findings.
    * five_year: Merlin(FiveYearPred=True) — six five-year disease probabilities.
    * report: Merlin's report-generation model (image encoder + RadLLaMA-7B with LoRA), loaded
      only when asked for because it needs a 28.5 GB download and about 16 GB of memory.
    """

    def __init__(self, device, mock, report_loader, force_report):
        self.device = device
        self.mock = mock
        self.report_loader = report_loader
        self.force_report = force_report
        self.state, self.detail = "loading", "Loading Merlin"
        self.core = None
        self.five_year = None
        self.report = None
        self.report_state, self.report_detail = "off", "Not loaded"
        self.lock = threading.Lock()
        self.busy = False
        self.text_cache: dict[str, np.ndarray] = {}

    # ---- loading

    def load(self):
        try:
            if self.mock:
                self.state, self.detail = "ready", "Mock mode: preprocessing is real, scores and reports are made up"
                return
            from merlin import Merlin

            from merlin.models.load import MODEL_CONFIGS

            skip_activation_checkpointing()
            skip_imagenet_download()
            self.detail = "Loading Merlin image and text encoders (first run downloads the weights)"
            for task in ("default", "five_year_disease_prediction"):
                link_checkpoint(MODEL_CONFIGS[task]["checkpoint"])
            core = Merlin()
            self.core = core.eval().to(self.device)
            self.detail = "Loading the five-year disease model"
            five = Merlin(FiveYearPred=True)
            del five.model.encode_text  # image-only task; frees the second Longformer
            self.five_year = five.eval().to(self.device)
            self.state, self.detail = "ready", f"Merlin ready on {self.device}"
        except Exception as exc:  # surfaced in the UI instead of killing the server
            self.state, self.detail = "error", f"{type(exc).__name__}: {exc}"
            raise

    def start_report_load(self):
        if self.report_state in ("loading", "ready"):
            return
        ram = total_ram_gb()
        if not self.mock and not self.force_report and self.device != "cuda" and ram is not None and ram < REPORT_MIN_RAM_GB:
            self.report_state = "error"
            self.report_detail = (
                f"This computer has {ram:.0f} GB of memory; the report model needs about 16 GB free "
                f"(start the server with --force-report to try anyway)."
            )
            return
        self.report_state, self.report_detail = "loading", "Loading the report model"
        threading.Thread(target=self._load_report, daemon=True).start()

    def _load_report(self):
        try:
            if self.mock:
                time.sleep(1.5)
                self.report_state, self.report_detail = "ready", "Mock report model"
                return
            self.report_detail = "Downloading or reading the 28.5 GB report checkpoint (first time takes a while)"
            dtype = torch.bfloat16 if self.device == "cpu" else torch.float16
            if self.report_loader == "official":
                model = load_report_official(dtype)
            else:
                model = load_report_lowmem(dtype, lambda msg: setattr(self, "report_detail", msg))
            self.report_detail = f"Moving the report model to {self.device}"
            self.report = model.eval().to(self.device)
            self.report_state, self.report_detail = "ready", f"Report model ready on {self.device}"
        except Exception as exc:
            self.report_state, self.report_detail = "error", f"{type(exc).__name__}: {exc}"
            raise

    def status(self):
        return {
            "state": self.state,
            "detail": self.detail,
            "device": self.device,
            "mock": self.mock,
            "busy": self.busy,
            "report": {"state": self.report_state, "detail": self.report_detail},
        }

    def require_ready(self):
        if self.state != "ready":
            raise HTTPException(503, f"Merlin is not ready: {self.detail}")

    # ---- inference (call with self.lock held)

    def encode_image(self, x):
        """Contrastive image embedding (unit length), phenotype probabilities, five-year probabilities."""
        if self.mock:
            rng = np.random.default_rng(int(hashlib.sha1(x.numpy().tobytes()[::4096]).hexdigest()[:8], 16))
            emb = rng.normal(size=512)
            return emb / np.linalg.norm(emb), rng.beta(0.3, 6, size=1692), rng.beta(1.2, 5, size=6)
        with torch.inference_mode():
            x = x.to(self.device)
            contrastive, ehr = self.core.model.encode_image(x)
            emb = contrastive.float().reshape(-1)
            emb = (emb / emb.norm()).cpu().numpy()
            phenotypes = torch.sigmoid(ehr.float()).reshape(-1).cpu().numpy()
            five = self.five_year(x).float().reshape(-1).cpu().numpy()
        return emb, phenotypes, five

    def encode_texts(self, texts):
        """Unit-length text embeddings, cached per phrase."""
        todo = [t for t in dict.fromkeys(texts) if t not in self.text_cache]
        for i in range(0, len(todo), 16):
            batch = todo[i:i + 16]
            if self.mock:
                for t in batch:
                    rng = np.random.default_rng(int(hashlib.sha1(t.encode()).hexdigest()[:8], 16))
                    v = rng.normal(size=512)
                    self.text_cache[t] = v / np.linalg.norm(v)
                continue
            with torch.inference_mode():
                emb = self.core.model.encode_text(batch).float()
                emb = (emb / emb.norm(dim=-1, keepdim=True)).cpu().numpy()
            for t, v in zip(batch, emb):
                self.text_cache[t] = v
        return np.stack([self.text_cache[t] for t in texts])


def load_report_official(dtype):
    """Merlin(RadiologyReport=True) exactly as published. Needs about twice the model size in RAM."""
    from merlin import Merlin
    from merlin.models.load import MODEL_CONFIGS

    link_checkpoint(MODEL_CONFIGS["report_generation"]["checkpoint"])
    model = Merlin(RadiologyReport=True).model
    model.decode_text.text_decoder.to(dtype)
    return model


def load_report_lowmem(dtype, progress):
    """Merlin's report model built without its 28 GB float32 copy of RadLLaMA-7B.

    The published loader downloads RadLLaMA-7B from Hugging Face, builds it in float32 and then
    overwrites every weight from Merlin's own checkpoint, which needs about 55 GB of RAM. This
    builds the same modules (same names, so the checkpoint loads unchanged) with the language
    model as empty placeholders, memory-maps the checkpoint and fills the language model in
    `dtype`. Only RadLLaMA's config and tokenizer are downloaded.
    """
    from accelerate import init_empty_weights
    from merlin.models import load as merlin_load
    from merlin.models.radiology_report_generation import (
        Adapter,
        Clip3DForTextGeneration,
        ModifiedImageEncoder,
        TextDecoder,
    )
    from peft import LoraConfig, get_peft_model
    from torch import nn
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    name = merlin_load.MODEL_CONFIGS["report_generation"]["checkpoint"]
    progress("Finding the 28.5 GB report checkpoint (the first time, it is downloaded from Hugging Face)")
    path = link_checkpoint(name)

    progress("Building the report model")
    model = Clip3DForTextGeneration.__new__(Clip3DForTextGeneration)
    nn.Module.__init__(model)
    model.encode_image = ModifiedImageEncoder()
    model.adapter = Adapter(2048, 4096)
    decoder = TextDecoder.__new__(TextDecoder)
    nn.Module.__init__(decoder)
    decoder.tokenizer = AutoTokenizer.from_pretrained(REPORT_LLM, use_fast=True, trust_remote_code=True)
    config = AutoConfig.from_pretrained(REPORT_LLM, trust_remote_code=True)
    with init_empty_weights():
        base = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
        # Same LoRA settings as merlin/models/radiology_report_generation.py.
        decoder.text_decoder = get_peft_model(
            base, LoraConfig(lora_alpha=16, lora_dropout=0.1, r=512, bias="none", task_type="CAUSAL_LM")
        )
    model.decode_text = decoder

    progress("Reading the report checkpoint")
    try:
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except Exception as exc:
        print(f"Memory-mapped load failed ({exc}); reading the whole checkpoint instead.")
        state = torch.load(path, map_location="cpu", weights_only=False)
    converted = {}
    for key in list(state):
        value = state.pop(key)
        if key.startswith("decode_text.") and value.is_floating_point():
            value = value.to(dtype)
        converted[key] = value
    missing, unexpected = model.load_state_dict(converted, strict=False, assign=True)
    del converted
    empty = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    empty += [n for n, b in model.named_buffers() if b.device.type == "meta"]
    if empty:
        raise RuntimeError(
            f"{len(empty)} report-model weights were not in the checkpoint (e.g. {empty[:3]}). "
            "Try --report-loader official on a machine with 64 GB of memory."
        )
    if missing or unexpected:
        print(f"Report checkpoint: {len(missing)} missing and {len(unexpected)} unexpected keys "
              f"(e.g. {missing[:2]} {unexpected[:2]})")
    return model


class QueueStreamer:
    """Minimal streamer for generate(): decodes the new tokens and hands text to `emit`."""

    def __init__(self, tokenizer, emit):
        from transformers import TextStreamer

        class _Streamer(TextStreamer):
            def on_finalized_text(self, text, stream_end=False):
                if text:
                    emit(text)

        self.streamer = _Streamer(tokenizer, skip_prompt=True, skip_special_tokens=True)


# --------------------------------------------------------------------------------------
# Uploaded cases


class Case:
    def __init__(self, workdir):
        self.id = uuid.uuid4().hex[:12]
        self.workdir = workdir
        self.files: list[InputFile] = []
        self.volume = None
        self.series = []
        self.series_uid = None
        self.jpeg = JpegOptions()
        self._input = None  # (model tensor, HU (Z, Y, X) in LPS order, world corners or None)
        self._input_path = None
        self._display = None  # (LPS (X, Y, Z) view of volume.nii, spacing, affine)
        self.features = None  # (embedding, phenotypes, five-year) from Engine.encode_image
        self.lock = threading.Lock()
        self.display_lock = threading.Lock()

    def convert(self):
        for path in self.workdir.glob("model_input*.nii*"):
            path.unlink()
        self._input = self._input_path = self._display = self.features = None
        self.volume, self.series, self.series_uid = build_volume(
            self.files, self.workdir, series_uid=self.series_uid, jpeg=self.jpeg
        )

    def to_json(self):
        return {
            "id": self.id,
            "volume": self.volume.to_json(),
            "series": [s.to_json() for s in self.series],
            "series_uid": self.series_uid,
            "jpeg": self.jpeg.to_json() if self.volume.source == "jpeg" else None,
        }

    def model_input(self):
        with self.lock:
            if self._input is None:
                tensor, ras, affine, corners = merlin_preprocess(self.volume.path)
                path = self.workdir / "model_input.nii.gz"
                hu = np.clip(np.rint(ras * (HU_MAX - HU_MIN) + HU_MIN), -32768, 32767).astype(np.int16)
                nib.save(nib.Nifti1Image(hu, affine), str(path))
                # RAS-ordered (X, Y, Z) -> LPS order, then (Z, Y, X) for the viewer.
                lps = hu[::-1, ::-1, :].transpose(2, 1, 0)
                self._input = (tensor, np.ascontiguousarray(lps), corners)
                self._input_path = path
            return self._input

    def display_volume(self):
        """The converted scan for viewing: an LPS-ordered (X, Y, Z) view of volume.nii (read
        from disk on demand), its voxel size in mm and its voxel-to-world affine."""
        with self.display_lock:
            if self._display is None:
                img = nib.load(str(self.volume.path), mmap="r")
                arr = np.asanyarray(img.dataobj)
                start = nib.orientations.io_orientation(img.affine)
                to_lps = nib.orientations.ornt_transform(start, nib.orientations.axcodes2ornt(("L", "P", "S")))
                data = nib.orientations.apply_orientation(arr, to_lps)  # flips and transposes are views
                affine = img.affine @ nib.orientations.inv_ornt_aff(to_lps, arr.shape)
                spacing = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
                self._display = (data, spacing, affine)
            return self._display

    def outline(self):
        """Where the model input lies in the original scan, as [z0, z1, y0, y1, x0, x1] in image
        coordinates (voxel i spans i..i+1), or None if it could not be located."""
        if self._input is None or self._input[2] is None:
            return None
        corners = self._input[2]
        _, _, affine = self.display_volume()
        vox = (np.linalg.inv(affine) @ np.c_[corners, np.ones(len(corners))].T).T[:, :3] + 0.5
        lo, hi = vox.min(axis=0), vox.max(axis=0)
        return [round(float(v), 2) for v in (lo[2], hi[2], lo[1], hi[1], lo[0], hi[0])]


def merlin_preprocess(path):
    """Run Merlin's own ImageTransforms on a NIfTI file.

    Returns the model input (1, 1, 224, 224, 160) float32 in 0..1, the same array as (X, Y, Z)
    in RAS order, its voxel-to-world affine, and the world-space corners of the input box
    (None if they could not be verified). The transforms are run one at a time so the volume
    just before padding and cropping is available; the final input is checked to be an exact
    sub-array of it, which gives its position.
    """
    from merlin.data.monai_transforms import ImageTransforms

    transforms = ImageTransforms.transforms
    names = [type(t).__name__ for t in transforms]
    at = names.index("SpatialPadd")
    data = {"image": str(path)}
    for t in transforms[:at]:
        data = t(data)
    before = data["image"]
    before_affine = np.asarray(getattr(before, "affine", np.eye(4)), dtype=float)
    before_arr = np.asarray(before.detach().cpu() if hasattr(before, "detach") else before)[0]
    for t in transforms[at:]:
        data = t(data)
    final = torch.as_tensor(data["image"]).as_subclass(torch.Tensor).float().contiguous()
    arr = final[0].numpy()

    offset = centre_offset(before_arr.shape, arr.shape)
    shift = np.eye(4)
    shift[:3, 3] = offset
    affine = before_affine @ shift
    corners = None
    if offset_matches(before_arr, arr, offset):
        lo = np.array(offset, dtype=float) - 0.5
        hi = lo + np.array(arr.shape, dtype=float)
        box = np.array([[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        corners = (before_affine @ box.T).T[:, :3]
    return final.unsqueeze(0), arr, affine, corners


def centre_offset(size, target):
    """Index in the un-padded volume of the model input's first voxel, per axis, following MONAI's
    SpatialPad (symmetric: floor half before) and CenterSpatialCrop (start = n // 2 - t // 2)."""
    out = []
    for n, t in zip(size, target):
        out.append(-((t - n) // 2) if n < t else n // 2 - t // 2)
    return out


def offset_matches(before, final, offset):
    """True if `final` equals `before` shifted by `offset` wherever they overlap."""
    src, dst = [], []
    for o, n, t in zip(offset, before.shape, final.shape):
        a, b = max(0, -o), min(t, n - o)
        if b <= a:
            return False
        dst.append(slice(a, b))
        src.append(slice(a + o, b + o))
    return np.array_equal(final[tuple(dst)], before[tuple(src)])


class CaseStore:
    def __init__(self, root):
        self.root = Path(root)
        self.cases: OrderedDict[str, Case] = OrderedDict()
        self.lock = threading.Lock()

    def new(self):
        case = Case(Path(tempfile.mkdtemp(prefix="case_", dir=self.root)))
        with self.lock:
            self.cases[case.id] = case
            while len(self.cases) > MAX_CASES:
                _, old = self.cases.popitem(last=False)
                shutil.rmtree(old.workdir, ignore_errors=True)
        return case

    def get(self, case_id):
        with self.lock:
            case = self.cases.get(case_id)
            if case is not None:
                self.cases.move_to_end(case_id)
        if case is None or case.volume is None:
            raise HTTPException(404, "Volume not found or expired; please drop the files again.")
        return case

    def drop(self, case_id):
        with self.lock:
            case = self.cases.pop(case_id, None)
        if case is not None:
            shutil.rmtree(case.workdir, ignore_errors=True)


# --------------------------------------------------------------------------------------
# Analysis


def case_features(engine, case):
    tensor, _, _ = case.model_input()
    with engine.lock:
        if case.features is None:
            engine.busy = True
            try:
                case.features = engine.encode_image(tensor)
            finally:
                engine.busy = False
        return case.features


def score(engine, emb, presence, absence):
    """Zero-shot score as in the paper: mean cosine similarity to the presence phrases minus the
    mean to the absence phrases. Positive means the scan sits closer to the presence phrases."""
    with engine.lock:
        sims = engine.encode_texts(presence + absence) @ emb
    pos, neg = sims[: len(presence)], sims[len(presence):]
    return {
        "margin": round(float(pos.mean() - neg.mean()), 5),
        "presence": [{"text": t, "sim": round(float(s), 5)} for t, s in zip(presence, pos)],
        "absence": [{"text": t, "sim": round(float(s), 5)} for t, s in zip(absence, neg)],
    }


def analyze(engine, case, phenotype_names):
    started = time.time()
    emb, phenotypes, five = case_features(engine, case)
    definitions = load_findings()
    with engine.lock:  # embed every phrase in a few batches; the scores below hit the cache
        engine.busy = True
        try:
            engine.encode_texts([p for f in definitions for p in f["presence"] + f["absence"]])
        finally:
            engine.busy = False
    findings = []
    for f in definitions:
        result = score(engine, emb, f["presence"], f["absence"])
        findings.append({"name": f["name"], "group": f["group"], **result})
    order = np.argsort(-phenotypes)
    return {
        "findings": findings,
        "phenotypes": [
            [phenotype_names[i][0], phenotype_names[i][1], round(float(phenotypes[i]), 5)]
            for i in order
            if i < len(phenotype_names)
        ],
        "five_year": [
            {"code": code, "name": name, "prob": round(float(p), 5)} for (code, name), p in zip(FIVE_YEAR, five)
        ],
        "seconds": round(time.time() - started, 1),
    }


# --------------------------------------------------------------------------------------
# Report generation


def report_events(engine, case, organs, max_new_tokens, stop):
    """Yield report events from a worker thread that holds the model lock for the whole report."""
    events: queue.Queue = queue.Queue()
    labels = dict(ORGANS)

    def worker():
        with engine.lock:
            engine.busy = True
            try:
                if stop.is_set():
                    return
                if engine.mock:
                    mock_report(organs, labels, events.put, stop)
                else:
                    real_report(engine, case, organs, labels, max_new_tokens, events.put, stop)
            except Exception as exc:
                events.put({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
            finally:
                engine.busy = False
                events.put(None)

    if engine.lock.locked():
        yield {"type": "status", "message": "Waiting for the previous computation to finish"}
    threading.Thread(target=worker, daemon=True).start()
    while True:
        item = events.get()
        if item is None:
            return
        yield item


def real_report(engine, case, organs, labels, max_new_tokens, put, stop):
    from transformers import StoppingCriteria, StoppingCriteriaList

    model = engine.report
    decoder = model.decode_text
    tok = decoder.tokenizer
    dtype = next(decoder.text_decoder.parameters()).dtype
    tensor, _, _ = case.model_input()

    class Stop(StoppingCriteria):
        def __init__(self, flag):
            self.flag = flag

        def __call__(self, input_ids, scores, **kwargs):
            if stop.is_set() or self.flag.is_set():
                return True
            return input_ids.shape[1] >= len(REPORT_EOS) and input_ids[0, -len(REPORT_EOS):].tolist() == REPORT_EOS

    put({"type": "status", "message": f"Encoding the scan on {engine.device}"})
    with torch.inference_mode():
        image = model.adapter(model.encode_image(tensor.to(engine.device))).to(dtype)
        embed = decoder.text_decoder.model.model.embed_tokens
        for key in organs:
            if stop.is_set():
                return
            put({"type": "section", "organ": key, "label": labels[key]})
            # Same prompt and decoding settings as documentation/report_generation_demo.py.
            ids = tok([f"Generate a radiology report for {key}###\n"], return_tensors="pt").input_ids[:, 1:]
            inputs = torch.cat((image, embed(ids.to(engine.device))), dim=1)
            ended = threading.Event()
            text = {"all": "", "sent": 0}

            def emit(chunk):
                text["all"] += chunk
                cut = text["all"].find("###")
                if cut >= 0:
                    visible = text["all"][:cut]
                    ended.set()
                else:
                    visible = text["all"].rstrip("#")  # hold back a possible start of '###'
                if len(visible) > text["sent"]:
                    put({"type": "token", "text": visible[text["sent"]:]})
                    text["sent"] = len(visible)

            streamer = QueueStreamer(tok, emit).streamer
            decoder.text_decoder.generate(
                inputs_embeds=inputs,
                do_sample=False,
                num_beams=1,
                repetition_penalty=1.2,
                max_new_tokens=max_new_tokens,
                stopping_criteria=StoppingCriteriaList([Stop(ended)]),
                streamer=streamer,
                pad_token_id=tok.eos_token_id,
            )
            put({"type": "section_end", "organ": key})


MOCK_SENTENCES = {
    "lower thorax": "Mock text. No pleural effusion. Mild dependent atelectasis.",
    "liver": "Mock text. Normal size and attenuation. No focal lesion.",
    "musculoskeletal": "Mock text. Degenerative change of the lumbar spine.",
}


def mock_report(organs, labels, put, stop):
    put({"type": "status", "message": "Mock mode: no report model ran"})
    for key in organs:
        if stop.is_set():
            return
        put({"type": "section", "organ": key, "label": labels[key]})
        for word in MOCK_SENTENCES.get(key, "Mock text. Normal.").split(" "):
            if stop.is_set():
                return
            time.sleep(0.03)
            put({"type": "token", "text": word + " "})
        put({"type": "section_end", "organ": key})


# --------------------------------------------------------------------------------------
# App


def create_app(engine: Engine, store: CaseStore) -> FastAPI:
    app = FastAPI(title="Merlin reader", docs_url=None, redoc_url=None)
    phenotype_names = load_phenotypes()

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/status")
    def status():
        return engine.status()

    @app.get("/api/meta")
    def meta():
        return {
            "organs": [{"key": k, "label": v} for k, v in ORGANS],
            "findings": load_findings(),
            "five_year": [{"code": c, "name": n} for c, n in FIVE_YEAR],
            "input": {"shape": INPUT_SHAPE, "spacing": INPUT_SPACING},
        }

    @app.post("/api/cases")
    async def create_case(request: Request):
        form = await request.form(max_files=MAX_UPLOAD_FILES, max_fields=50)
        uploads = [v for k, v in form.multi_items() if k == "files" and hasattr(v, "read")]
        if not uploads:
            raise HTTPException(400, "No files received.")
        case = store.new()
        raw = case.workdir / "raw"
        raw.mkdir()
        try:
            for i, upload in enumerate(uploads):
                name = upload.filename or f"file{i}"
                suffix = ".nii.gz" if name.lower().endswith(".nii.gz") else Path(name).suffix.lower()
                target = raw / f"{i:06d}{suffix[:12]}"
                with open(target, "wb") as fh:
                    shutil.copyfileobj(upload.file, fh)
                case.files.append(InputFile(target, name))
            options = json.loads(form.get("options") or "{}")
            case.jpeg = JpegOptions.from_json(options.get("jpeg"))
            case.files = await run_in_threadpool(expand_zips, case.files, case.workdir)
            await run_in_threadpool(case.convert)
        except ConversionError as exc:
            store.drop(case.id)
            raise HTTPException(422, str(exc))
        except Exception:
            store.drop(case.id)
            raise
        finally:
            await form.close()
        return case.to_json()

    @app.post("/api/cases/{case_id}/convert")
    async def reconvert(case_id: str, request: Request):
        case = store.get(case_id)
        body = await request.json()
        if body.get("series_uid"):
            case.series_uid = body["series_uid"]
        if body.get("jpeg") is not None:
            try:
                case.jpeg = JpegOptions.from_json(body["jpeg"])
            except ConversionError as exc:
                raise HTTPException(422, str(exc))
        try:
            await run_in_threadpool(case.convert)
        except ConversionError as exc:
            raise HTTPException(422, str(exc))
        return case.to_json()

    @app.delete("/api/cases/{case_id}")
    def delete_case(case_id: str):
        store.drop(case_id)
        return {"ok": True}

    @app.get("/api/cases/{case_id}/crop")
    async def crop(case_id: str):
        case = store.get(case_id)
        _, vol, _ = await run_in_threadpool(case.model_input)
        return Response(
            gzip.compress(vol.astype("<i2").tobytes(), compresslevel=1),
            media_type="application/octet-stream",
            headers={
                "Content-Encoding": "gzip",
                "X-Shape": ",".join(str(n) for n in vol.shape),
                "X-Spacing": f"{INPUT_SPACING[2]},{INPUT_SPACING[1]},{INPUT_SPACING[0]}",  # mm, (Z, Y, X)
                "Cache-Control": "no-store",
            },
        )

    @app.get("/api/cases/{case_id}/original")
    def original_info(case_id: str):
        case = store.get(case_id)
        data, spacing, _ = case.display_volume()
        x, y, z = data.shape
        return {
            "shape": [z, y, x],
            "spacing": [round(float(spacing[2]), 4), round(float(spacing[1]), 4), round(float(spacing[0]), 4)],
            "outline": case.outline(),
        }

    @app.get("/api/cases/{case_id}/original/{plane}/{k}")
    def original_slice(case_id: str, plane: str, k: int):
        case = store.get(case_id)
        data, _, _ = case.display_volume()  # LPS (X, Y, Z)
        depth = {"axial": data.shape[2], "coronal": data.shape[1], "sagittal": data.shape[0]}.get(plane)
        if depth is None or not 0 <= k < depth:
            raise HTTPException(404, "No such slice.")
        # Same screen orientation as the model input: rows A->P or S->I, columns R->L or A->P.
        if plane == "axial":
            image = data[:, :, k].T
        elif plane == "coronal":
            image = data[:, k, :].T[::-1]
        else:
            image = data[k, :, :].T[::-1]
        image = np.asarray(image)
        if image.dtype != np.int16:
            image = np.clip(np.rint(image), -32768, 32767)
        payload = np.ascontiguousarray(image, dtype="<i2").tobytes()
        return Response(
            gzip.compress(payload, compresslevel=1),
            media_type="application/octet-stream",
            headers={"Content-Encoding": "gzip", "X-Shape": f"{image.shape[0]},{image.shape[1]}", "Cache-Control": "no-store"},
        )

    @app.get("/api/cases/{case_id}/download/{kind}")
    async def download(case_id: str, kind: str):
        case = store.get(case_id)
        if kind == "volume":
            path, name = case.volume.path, "merlin_volume" + "".join(case.volume.path.suffixes)
        elif kind == "input":
            await run_in_threadpool(case.model_input)
            path, name = case._input_path, "merlin_model_input.nii.gz"
        else:
            raise HTTPException(404, "Nothing to download.")
        return FileResponse(path, filename=name, media_type="application/octet-stream")

    @app.post("/api/cases/{case_id}/analyze")
    async def analyze_case(case_id: str):
        engine.require_ready()
        case = store.get(case_id)
        try:
            return await run_in_threadpool(analyze, engine, case, phenotype_names)
        except json.JSONDecodeError as exc:
            raise HTTPException(500, f"findings.json is not valid JSON: {exc}")

    @app.post("/api/cases/{case_id}/query")
    async def query(case_id: str, request: Request):
        engine.require_ready()
        case = store.get(case_id)
        body = await request.json()
        presence = [str(t).strip() for t in body.get("presence", []) if str(t).strip()][:12]
        absence = [str(t).strip() for t in body.get("absence", []) if str(t).strip()][:12]
        if not presence:
            raise HTTPException(400, "Enter at least one phrase describing the finding.")
        if not absence:
            absence = [f"no {p}" for p in presence]
        emb = (await run_in_threadpool(case_features, engine, case))[0]
        return await run_in_threadpool(score, engine, emb, presence, absence)

    @app.post("/api/report/load")
    def report_load():
        engine.require_ready()
        engine.start_report_load()
        return engine.status()

    @app.post("/api/report")
    async def report(request: Request):
        body = await request.json()
        case = store.get(body.get("case_id", ""))
        if engine.report_state != "ready":
            raise HTTPException(503, f"The report model is not loaded: {engine.report_detail}")
        known = dict(ORGANS)
        organs = [o for o in body.get("organs", list(known)) if o in known] or list(known)
        max_new_tokens = int(min(max(int(body.get("max_new_tokens", 128)), 16), 512))
        await run_in_threadpool(case.model_input)
        stop = threading.Event()
        source = report_events(engine, case, organs, max_new_tokens, stop)

        async def events():
            started = time.time()
            try:
                iterator = iter(source)
                while True:
                    item = await run_in_threadpool(next, iterator, None)
                    if item is None:
                        break
                    yield sse(item)
                yield sse({"type": "done", "seconds": round(time.time() - started, 1)})
            except Exception as exc:
                yield sse({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
            finally:
                stop.set()

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"}
        )

    return app


def sse(payload):
    return f"data: {json.dumps(payload)}\n\n"


# --------------------------------------------------------------------------------------


def exit_cleanly_on_signals():
    """Closing the Terminal window ends the server with SIGHUP or SIGTERM. By default both kill Python
    on the spot (uvicorn passes SIGTERM on once it has shut down), so the uploads would be left behind."""
    signals = [getattr(signal, name) for name in ("SIGTERM", "SIGHUP") if hasattr(signal, name)]

    def stop(*_):
        for s in signals:
            signal.signal(s, signal.SIG_IGN)  # a second one must not interrupt the clean-up
        sys.exit(0)

    for s in signals:
        signal.signal(s, stop)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1", help="Use 0.0.0.0 only on a trusted network")
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--device", default="auto", help="auto, cuda, cuda:1, mps or cpu")
    parser.add_argument("--mock", action="store_true", help="Skip model weights; made-up scores and report text")
    parser.add_argument("--report-loader", choices=("lowmem", "official"), default="lowmem",
                        help="lowmem (default) needs ~16 GB; official is Merlin's own loader and needs ~55 GB")
    parser.add_argument("--force-report", action="store_true", help="Allow loading the report model on small-memory machines")
    args = parser.parse_args()

    engine = Engine(pick_device(args.device), args.mock, args.report_loader, args.force_report)
    upload_root = Path(tempfile.mkdtemp(prefix="merlin_reader_"))
    atexit.register(shutil.rmtree, upload_root, True)
    exit_cleanly_on_signals()
    store = CaseStore(upload_root)

    threading.Thread(target=engine.load, daemon=True).start()
    print(f"Merlin reader: http://{args.host}:{args.port}  (device: {engine.device}{', mock' if args.mock else ''})")
    uvicorn.run(create_app(engine, store), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
