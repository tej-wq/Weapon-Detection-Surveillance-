# Weapon-Detection-Surveillance-

Real-Time Weapon Detection Using YOLOv8 and YOLOv11

This FastAPI project provides image, batch, video, and optional webcam
inference using the local YOLOv8 Nano and YOLO11 Nano checkpoints, plus a CNN
feature-map demonstration, SQLite history, dataset audit, and PDF/CSV reports.
The pretrained Nano weights detect COCO classes. The CNN page demonstrates
convolution, ReLU, and max-pooling; it is not a trained CNN classifier.

## Important dataset and metric status

The bundled `dataset/data.yaml` and the Roboflow export contain weapon labels
(`Rifle`, `knife`, `pistol`, `shot-gun`, and `submachine-gun`), and their
configured split paths do not resolve from this project layout. They are not a
harmless everyday-object dataset. The app audits and blocks training on that
data. No training was run and no checkpoint was changed.

The dataset was provided by a Roboflow user under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original
attribution and source link are included in
`Yolo Weapon Detection.v1-weapons-2100-4000.yolov8/README.roboflow.txt`.

The custom checkpoint `runs/weapon_model/weights/best.pt` is included. The
project does not currently contain a valid harmless labeled
training/validation/test set. Therefore the app does not show the old
illustrative precision/recall/mAP values as measured results. The live
comparison measures latency on the same synthetic frame only; accuracy metrics
require a real, labeled, harmless validation dataset.

## Run locally (PowerShell)

From the project directory:

```powershell
.\weapon_env\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Or create an environment if `weapon_env` is unavailable:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open:

- Dashboard: <http://127.0.0.1:8000>
- API health: <http://127.0.0.1:8000/health>
- Swagger: <http://127.0.0.1:8000/docs>

The first request that uses each model loads its checkpoint and can take several
seconds on CPU. The Live Monitoring and Camera Capture pages request browser
camera access only after the operator clicks Start. Live frames are analyzed
without being added to detection history; explicit capture-and-detect actions
save the captured image and detection record.

## Live monitoring and human-reviewed incidents

- Start Monitoring requests camera permission, registers a SQLite session, and
  performs live object inference. Stop, Pause, and Resume control that session.
- Capture Image and Run Detection are separate actions. Captured snapshots,
  detection results, and monitoring session metadata are retained in SQLite.
- Processed videos create a history record with model detections, bounding boxes,
  sampled frame numbers, and video-relative timestamps. The Detection Summary
  displays record/detail IDs, actual classes, confidence, source, model, and
  local display time; an incident can be linked to one selected object result.
- Alert History supports status filtering and text search, and includes linked
  object details, review notes, snapshots, and acknowledgment/resolution times.
- Object labels and confidence scores do not determine safety. Only an
  operator-flagged unresolved alert changes the banner to
  `POTENTIAL SECURITY INCIDENT – HUMAN VERIFICATION REQUIRED`.
- Audible and browser alerts are operator-controlled. Email escalation is off
  unless SMTP settings, configured authorized recipients, and
  `ALERT_EMAIL_AUTH_TOKEN` are supplied. Sending also requires an acknowledged
  or resolved incident, an operator name, and explicit confirmation.
- Application shutdown affects only the server process. It is disabled unless
  `ADMIN_SHUTDOWN_TOKEN` is configured and the operator confirms the action.
- Monitoring clocks use the machine's local timezone; stored incident,
  capture, session, and health-event timestamps are UTC.

To configure optional email or shutdown settings, copy `.env.example` to `.env`
and fill in only values authorized for your deployment. Do not commit `.env` or
send incident emails to unapproved recipients. Camera availability depends on
browser permission and attached hardware; this project does not contact
emergency services.

## Tests

```powershell
python -m pytest -q
```

Tests use a temporary SQLite database and synthetic image inputs. The YOLO
inference/latency tests load the supplied checkpoints; they do not train models
or use the bundled weapon-labeled data.

## Standalone inference

Provide a local image containing harmless everyday objects:

```powershell
python first_detection.py --source .\path\to\image.jpg --model yolo11
python detection_details.py --source .\path\to\image.jpg --model yolov8
```

Annotated outputs are written to `processed_images`. Do not pass the bundled
weapon dataset as a demonstration input when following the harmless-object
project objective.

## Training

Training requires a separate valid harmless-object YOLO dataset with correctly
resolved train and validation paths and valid labels. The app and
`train.py` refuse the bundled dataset. Once a suitable dataset has been
configured:

```powershell
python train.py --data .\path\to\harmless-data.yaml --model yolo11 --epochs 10
```

Training output uses a unique run name under `runs`; existing checkpoints are
not overwritten. Training on the current bundled data is intentionally blocked.

## Deployment

Docker files are provided for a single-worker container. After Docker is
installed and running:

```powershell
Copy-Item .env.example .env
docker compose up --build
```

The dashboard is available at <http://127.0.0.1:8000>. Persistent database,
uploads, processed videos/images, reports, and dataset files are mounted as
volumes. This is a local container deployment, not a cloud deployment.

For a native Uvicorn deployment using `.env`:

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8000 --env-file .env
```
