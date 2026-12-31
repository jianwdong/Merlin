# Merlin web UI

A drag-and-drop page for running Stanford's Merlin on your own abdominal CTs. Drop a
scan and the page converts it into the volume Merlin expects, shows the exact box the
model reads, and lists Merlin's zero-shot findings, phenotype probabilities and five-year
disease risk. It can also write an organ-by-organ findings report with Merlin's
report-generation model.

**Research use only.** Model output can be wrong and must be reviewed by a qualified
professional. Do not use it for clinical diagnosis or treatment decisions.

## What you can drop

| Input | How it is handled |
|---|---|
| DICOM folder, files, or `.zip` (any file names, nested folders) | Grouped by series. The largest CT series is picked by default (as in the Merlin dataset), and you can switch series in the page. Slices are ordered by `ImagePositionPatient`, rescaled to Hounsfield units, and kept in true patient geometry, including oblique and tilted acquisitions. Localizers in the same series are ignored. Compressed transfer syntaxes (JPEG, JPEG-LS, JPEG 2000) are decoded with pylibjpeg. |
| NIfTI (`.nii`, `.nii.gz`) | Used as is (Merlin's native input). |
| JPEG/PNG stack of axial slices | Sorted by file name (`slice 2` comes before `slice 10`) and turned into an approximate volume using the export window, display FOV, and slice spacing you enter. |

**JPEGs are a fallback.** A display image stores window-levelled grey values, not HU, so
anything outside the export window is lost. If you have to use JPEGs, export them with a
wide window (WL 0 / WW 2000) and enter the real FOV and slice spacing.

## Run it

From the repository root, in a Python 3.10+ environment:

```bash
python -m pip install -e . -r webapp/requirements.txt
python webapp/server.py
```

Then open <http://127.0.0.1:7862>. (The NV-Reason-CT reader uses 7860 and the MedGemma
reader 7861, so all three can run at once.) The first start downloads Merlin's image and
text encoders, the five-year model and Clinical-Longformer, about 2.2 GB in all, into the
Hugging Face cache: `~/.cache/huggingface/hub`, or the folder in `HF_HUB_CACHE` if you set
it, for example to an external drive. Merlin looks for its own checkpoints in
`merlin/models/checkpoints`, so the reader puts links to them there; a real file already in
that folder is used as it is. Merlin's code would also download ImageNet ResNet-152 weights
and then overwrite all of them; the reader skips that download.

| Hardware | Notes |
|---|---|
| Apple Silicon Mac (MPS) | Findings, phenotypes and risk run on any recent Mac. The report model needs about 16 GB of free memory, so a 32 GB Mac is the practical minimum. `PYTORCH_ENABLE_MPS_FALLBACK=1` is set automatically, so 3D operations that MPS lacks run on the CPU. |
| NVIDIA GPU (Linux) | Merlin was trained on a single 48 GB A6000. The report model in float16 needs about 16 GB of GPU memory. |
| CPU only | Works, but encoding a scan is slow and the report is very slow. |

Useful flags:

```bash
python webapp/server.py --device cuda:1          # pick a GPU (default: auto)
python webapp/server.py --mock                   # no weights: real conversion and preprocessing, made-up results
python webapp/server.py --report-loader official # Merlin's own report loader (needs ~55 GB RAM)
python webapp/server.py --force-report           # allow the report model on a machine with <24 GB RAM
python webapp/server.py --host 0.0.0.0           # listen on the network (trusted networks only)
```

### One-click start on a Mac

Create a conda environment named `merlin` once, from the repository root:

```bash
conda create -y -n merlin python=3.10
conda run -n merlin python -m pip install -e . -r webapp/requirements.txt
```

After that, double-click `webapp/start_merlin.command` in Finder. It starts the server in a
Terminal window, opens the page in your default browser when the server is ready, and
stops the server when you close that window. To use a different Python, set
`MERLIN_PYTHON`; to use another port, set `MERLIN_PORT`.

### Using a remote GPU server

Run the server on the GPU machine, keep it bound to localhost, and tunnel the port:

```bash
ssh -L 7862:127.0.0.1:7862 user@gpu-box   # then on the GPU box: python webapp/server.py
```

## Privacy

- The page loads no third-party scripts, fonts, or analytics. Uploaded files go only to
  the server you started.
- Uploads and converted volumes are kept in a temporary folder. The four most recent
  cases are kept, older ones are deleted, and the folder is removed when the server exits.
  **Clear** deletes a case immediately.
- The converted NIfTI keeps only voxel data and geometry, with no DICOM header fields.
  You are still responsible for de-identification and for handling data under your
  institution's rules.

## What Merlin sees

The server runs Merlin's own preprocessing, `merlin.data.monai_transforms.ImageTransforms`,
unchanged: reorient to RAS, resample to 1.5 × 1.5 × 3 mm (bilinear), map −1000…1000 HU to
0…1 with clipping, pad with 0 (−1000 HU) and centre-crop to 224 × 224 × 160. That is a box
of 33.6 × 33.6 × 48 cm around the centre of the scan. On a longer scan, such as
chest–abdomen–pelvis, only the middle 48 cm is kept, as in Merlin's pipeline. The
**Model input** view shows that box in HU (clipped at ±1000); **Original** shows the full
scan with the box outlined. The tests check that the reader's model input is identical
to the output of `ImageTransforms`.

## The results

The scan is encoded once; every tab reuses that encoding.

- **Findings (zero-shot).** The scan's contrastive embedding is compared with
  Clinical-Longformer embeddings of phrases saying a finding is present and phrases
  saying it is absent. The score is the mean cosine similarity to the "present" phrases
  minus the mean to the "absent" phrases, and a positive score is called present. That is
  the method in the paper. The paper's own 30 findings and phrases are not in the Merlin
  code, so `findings.json` holds this reader's set of 35, written in the same style
  ("large volume ascites present" / "no ascites"). Edit it freely; **Re-run** re-reads it.
  Under the table you can score your own phrases (separate several with `;`; absent
  phrases default to "no …").
- **Phenotypes.** The sigmoid of Merlin's 1,692 PheWAS phecode logits, sorted, with
  names from `documentation/phenotypes.csv`. These come from the same checkpoint as the
  findings (`Merlin()`, equivalent to `Merlin(PhenotypeCls=True)`).
- **5-year risk.** `Merlin(FiveYearPred=True)`. The six outputs are labelled in the order
  of `documentation/demo.py`: CVD, IHD, HTN, DM, CKD, OST.
- **Report.** `Merlin(RadiologyReport=True)`: the image encoder's last feature map
  (490 tokens) through a linear adapter into RadLLaMA-7B with LoRA. Each section is
  generated separately with the prompt `Generate a radiology report for <organ>###`.
  Decoding matches `documentation/report_generation_demo.py`: greedy, repetition penalty
  1.2, 128 new tokens, stop at `###`. The model is loaded only when you click **Load report
  model**.

### Report model memory

Merlin's published loader downloads RadLLaMA-7B, builds it in float32 (28 GB) and then
overwrites every weight from Merlin's own 28.5 GB checkpoint, so it needs about 55 GB of
RAM. The default `--report-loader lowmem` builds the same modules with the language model
as empty placeholders (using `accelerate.init_empty_weights`), memory-maps the checkpoint
and fills the language model in float16 (bfloat16 on CPU). The parameter names are the
same, so the checkpoint loads unchanged, and only RadLLaMA's configuration and tokenizer
are downloaded. The image encoder and adapter stay in float32. If a weight is missing
from the checkpoint, loading stops with an error rather than running with a placeholder.
`--report-loader official` uses Merlin's loader unchanged.

## Files

- `server.py`: FastAPI server for uploads, conversion, Merlin preprocessing, analysis and streamed report generation.
- `convert.py`: DICOM, JPEG/PNG and NIfTI conversion to a HU volume (shared with the NV-Reason-CT reader).
- `findings.json`: zero-shot findings and their phrases.
- `static/index.html`: the page (plain HTML/CSS/JS, no build step).
- `test_convert.py`: conversion round-trip tests on a synthetic phantom.
- `test_server.py`: preprocessing identical to Merlin's, input-box geometry, and the whole API in mock mode.
- `LICENSE`: MIT License for the reader (this folder). Merlin's code and weights keep their own MIT license.

Run the tests with `python -m pytest webapp` (no model weights needed).

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/status` | Loading state of the main models and of the report model |
| `GET` | `/api/meta` | Report sections, zero-shot findings, five-year labels, input geometry |
| `POST` | `/api/cases` | Multipart upload (`files` fields, optional `options` JSON); returns the case |
| `POST` | `/api/cases/{id}/convert` | Re-convert with `{"series_uid": ...}` or `{"jpeg": {...}}` |
| `GET` | `/api/cases/{id}/crop` | Model input as gzip-compressed little-endian int16 HU, shape in `X-Shape` and voxel size in `X-Spacing` (both Z,Y,X), LPS order |
| `GET` | `/api/cases/{id}/original` | Original scan's shape and voxel size (Z,Y,X) and the input box as `[z0, z1, y0, y1, x0, x1]` in image coordinates |
| `GET` | `/api/cases/{id}/original/{axial\|coronal\|sagittal}/{k}` | One original slice as gzip-compressed int16 HU, rows × columns in `X-Shape`, oriented as on screen |
| `GET` | `/api/cases/{id}/download/{volume\|input}` | Download the converted volume or the model input (NIfTI, HU, in its true position) |
| `POST` | `/api/cases/{id}/analyze` | Findings, all 1,692 phenotypes (sorted) and five-year probabilities |
| `POST` | `/api/cases/{id}/query` | `{"presence": [...], "absence": [...]}`; zero-shot score for your own phrases |
| `POST` | `/api/report/load` | Start loading the report model |
| `POST` | `/api/report` | `{"case_id", "organs", "max_new_tokens"}`; Server-Sent Events: `status`, `section`, `token`, `section_end`, `error`, `done` |
| `DELETE` | `/api/cases/{id}` | Delete a case and its files |
