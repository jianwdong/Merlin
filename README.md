# Merlin Reader

**Drag an abdominal CT into your browser, see exactly what the AI is looking at, and get its findings, risk scores and a draft report, all on your own computer.**

![The reader with a sample CT loaded and Merlin's findings scored](assets/reader.png)

Stanford's [Merlin](https://www.nature.com/articles/s41586-026-10181-8) is an
AI model that looks at a whole abdominal CT in 3D. It learned from Stanford
CTs paired with their radiology reports and the patients' diagnosis codes. It
can say whether a scan looks more like "ascites present" or "no ascites",
estimate which diagnoses and future diseases a patient is likely to have, and
write a findings report one organ at a time. Stanford released it as code for
programmers. This project puts it behind a simple page that a radiologist,
trainee or researcher can use without writing any code.

> **For research and teaching only.** This is not a medical device. The model
> can miss findings and can report findings that are not there. Do not use it
> for diagnosis or treatment decisions.

## What it does

- **Opens the scans you already have.** Drag in a DICOM folder or `.zip` from
  a PACS export, or a NIfTI (`.nii`) file. A stack of JPEG or PNG slices also
  works as a last resort.
- **Shows you what the AI sees.** Before looking at any results, scroll
  through the exact box Merlin reads (33.6 × 33.6 × 48 cm), in axial, coronal
  and sagittal views. Press **O** to switch to the **original**
  full-resolution scan, with Merlin's box outlined. Keys **1–4** switch between
  soft tissue, lung, liver and bone windows, and **F** enlarges the image.
- **Measures.** Hover to read Hounsfield units, draw a **ruler** (R) for
  distances, or draw an **oval ROI** (E) for mean, SD, min/max and area. On
  the original scan, measurements use its full resolution. Use your PACS for
  clinical measurements.
- **Exports a case summary.** One click saves a single file named after the
  study, with key images, measurements and all of Merlin's results. It opens
  in any browser and prints to PDF.
- **Scores findings.** Merlin rates 35 common findings, such as ascites,
  hydronephrosis or appendicitis, as closer to "present" or "absent". You can
  type in any other finding too.
- **Estimates diagnoses and future disease.** Merlin gives a probability for
  1,692 groups of diagnosis codes, and for six diseases developing within
  five years: cardiovascular disease, ischemic heart disease, hypertension,
  diabetes, chronic kidney disease and osteoporosis.
- **Writes a draft report.** On request, Merlin writes a findings report one
  organ system at a time. All results come from Stanford's original weights.
- **Keeps scans private.** Everything runs on the computer you start it on.
  Nothing is uploaded, and the reader deletes its temporary copies when you
  close it.

## What you need

- A Mac with Apple silicon, or a Linux computer with an NVIDIA graphics card.
  The draft report needs **32 GB of memory** on a Mac, or 16 GB or more on
  the graphics card; everything else used under 6 GB on an M2 Max. The draft
  report has not been tested on a Mac yet, and Windows has not been tested.
- Free disk space: about 4 GB for the main models and the software, plus
  28.5 GB for the report model if you use it. The models download the first
  time you need them.
- A little patience. On the M2 Max, the main results appear about 10 seconds
  after you drop in a scan. The report is written one section at a time.

## Set it up on a Mac (one time)

1. Install [Miniforge](https://github.com/conda-forge/miniforge), a free
   Python installer. Download the macOS arm64 version and follow its
   instructions.
2. Download this project: click the green **Code** button at the top of this
   page, choose **Download ZIP**, and unzip it. (You can also clone it with
   GitHub Desktop.)
3. Open **Terminal**. Type `cd` followed by a space, drag the unzipped
   `Merlin` folder onto the Terminal window, and press Return. Then paste
   these two commands one at a time. The second takes a few minutes.

   ```bash
   conda create -y -n merlin python=3.10
   ```

   ```bash
   conda run -n merlin python -m pip install -e . -r webapp/requirements.txt
   ```

## Use it

1. In the `webapp` folder, double-click **`start_merlin.command`**. A Terminal
   window opens; leave it open while you work. Your browser then opens the
   reader. The first time, the models download before the page says
   **Ready**.
2. Drop in a scan and check the image. Anything outside Merlin's box is
   invisible to it.
3. Read the results under **Findings**, **Phenotypes** and **5-year risk**.
   For a draft report, open **Report**, click **Load report model**, then
   **Generate report**.
4. When you're done, close the Terminal window to stop the reader.

If macOS won't open `start_merlin.command` because it comes from an unidentified
developer, open **System Settings › Privacy & Security** and click
**Open Anyway**.

## Tips for good results

- **Use abdominal or abdomen–pelvis CTs.** That is what Merlin learned from.
  Chest-only, head and other scans are outside its training.
- **Use DICOM or NIfTI whenever you can.** JPEGs lose the Hounsfield units
  the model relies on.
- **Check the box before you trust a result.** Merlin keeps only the middle
  48 cm of a long scan, such as chest–abdomen–pelvis. If the organ you care
  about is outside the dashed box on the **Original** view, Merlin can't see
  it.
- **Treat the numbers as hints.** A finding score only says whether the scan
  sits closer to "present" or "absent" phrases; click a finding to see the
  phrases. The phenotype and five-year numbers are not calibrated
  probabilities.
- **Small findings can be missed.** Merlin sees the scan at 1.5 mm in plane
  and 3 mm between slices.

## How it works

The reader turns your files into a single 3D volume and runs Stanford's own
preprocessing code on it, so Merlin gets exactly the input it was built for.
It then passes that volume to Merlin's original models and shows the results
on the page. For technical details, settings, and the programming interface,
see [webapp/README.md](webapp/README.md).

## Credits and license

- The AI model, its training and the original research code are by the
  Stanford Machine Intelligence for Medical Imaging group (MIMI):
  [paper](https://www.nature.com/articles/s41586-026-10181-8),
  [model weights](https://huggingface.co/stanfordmimi/Merlin), and
  [original repository](https://github.com/StanfordMIMI/Merlin). Stanford's
  original README, including how to use Merlin from Python and how to request
  the Merlin dataset, is kept in [MERLIN_README.md](MERLIN_README.md).
- This project adds the reader in the [`webapp`](webapp) folder, released
  under the MIT License (see [webapp/LICENSE](webapp/LICENSE)). The scan in
  the picture above is a sample from
  [NVIDIA's NV-Reason-CT repository](https://github.com/NVIDIA-Medtech/NV-Reason-CT).
- Stanford's model and code are also released under the MIT License (see
  [LICENSE](LICENSE)).
- If you use Merlin in your work, please cite the paper: Blankemeier L,
  Kumar A, et al. Merlin: a computed tomography vision–language foundation
  model and dataset. *Nature* (2026).
  [doi:10.1038/s41586-026-10181-8](https://doi.org/10.1038/s41586-026-10181-8)
