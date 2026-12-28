
# ResQVision

AI-Based Road Accident Detection and Emergency Response System Using Computer Vision. ResQVision is a Universiti Utara Malaysia final year project prototype for detecting and verifying potential road accidents, recording incidents, and notifying designated personnel.

The current implementation includes the FastAPI scaffold, MySQL persistence, Telegram delivery, and an offline pipeline for analysing recorded traffic footage. The dashboard and account workflows build on this foundation. See the [requirements mapping](docs/requirements.md) for the module layout and verification targets.

## Install locally

Install Python 3.13 and open PowerShell in the project root.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux, use `python3.13 -m venv .venv` and run the remaining commands with `./.venv/bin/python`.

## Configure MySQL and apply migrations

Use a running MySQL 8.0.16 or later server. This schema relies on enforced [MySQL check constraints](https://dev.mysql.com/doc/refman/8.0/en/create-table-check-constraints.html).

For a fresh local setup, run the following in a MySQL administrative session and replace the sample password with your local password. The grants are scoped to the `resqvision` schema and cover application queries and migrations.

```sql
CREATE DATABASE resqvision CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci;
CREATE USER 'resqvision'@'localhost' IDENTIFIED BY 'replace-with-your-local-password';
GRANT SELECT, INSERT, UPDATE, DELETE, CREATE, ALTER, INDEX, DROP, REFERENCES
    ON resqvision.* TO 'resqvision'@'localhost';
```

Copy `.env.example` to `.env` for a new setup, or update your existing `.env`. Set `RESQVISION_DB_USER=resqvision` and `RESQVISION_DB_PASSWORD` to the password you chose. Adjust the host, port, and schema name if your MySQL setup differs. Each process environment setting takes precedence over the corresponding `.env` value. Git ignores `.env`.

```powershell
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m alembic current --check-heads
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Alembic owns schema changes. `alembic check` compares the database to the current model metadata. Downgrading the initial migration drops its three application tables and their records. Use downgrades on a disposable database when testing. [Alembic documentation](https://alembic.sqlalchemy.org/en/latest/autogenerate.html#running-alembic-check-to-test-for-new-upgrade-operations)

### Data model

| Table | Stores |
| --- | --- |
| `users` | A unique username, an already-computed password hash, and a role. |
| `incidents` | Detection and verification times, camera identifier or location, confidence from 0 to 1, and optional severity and private evidence reference. |
| `notifications` | An incident reference, Telegram chat ID, message, delivery status, and either Telegram's message ID on success or a diagnostic code on failure. A `sent` notification requires a send time. |

Pass UTC datetimes to the persistence layer with the timezone offset removed after conversion to UTC. The database stores them with microsecond precision. The incident reference prevents orphaned notifications and protects incidents with notification history from deletion.

## Configure Telegram alerts

Apply migrations with `alembic upgrade head`. In your local `.env` or process environment, set `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, and `RESQVISION_DASHBOARD_BASE_URL`. Keep the token in local configuration or a secret manager. Use the exact name `TELEGRAM_BOT_TOKEN`. For a private chat, open the bot in Telegram and press **Start** before it sends alerts. [Telegram bot setup](https://core.telegram.org/bots/features#botfather)

Set the dashboard base URL to the address recipients can reach. Alerts use `<base URL>/incidents/<id>`. The dashboard will need to serve that path. The Telegram message contains the incident ID, UTC detection time, camera location (or camera ID if the location is missing), and confidence. [Telegram sendMessage reference](https://core.telegram.org/bots/api#sendmessage)

The video pipeline calls `record_verified_incident` once a candidate passes verification and you enable `--record`. It supplies a timezone-aware verification time and enables sending only with `--notify`. The migration leaves legacy verification timestamps empty, so old records are skipped by automatic delivery.

MySQL stores the delivery attempt before the service calls Telegram. `pending` means a send was reserved, `sent` means Telegram confirmed it, `failed` means Telegram rejected it, and `unknown` means the outcome could not be confirmed. A repeat request for the same incident ID and chat returns the existing notification. Check the Telegram chat before taking action on `unknown` or an old `pending` record, since Telegram may already have received the message.

## Analyse a recorded traffic clip

Install the optional vision dependencies from the project root. Use a trusted Ultralytics YOLO detection checkpoint with road-user classes. The examples use `models/yolo11n.pt`. [Official YOLO11 weights](https://github.com/ultralytics/assets/releases/tag/v8.3.0)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-vision.txt
.\.venv\Scripts\python.exe -m app.vision data\traffic.mp4
```

Replace `data\traffic.mp4` with your recorded clip. Start with fixed-camera, constant-frame-rate footage. The command prints one JSON object for each verified event and a summary with total frames, frames containing road-user tracks, candidates, and verified events. This preview mode runs without database writes or Telegram delivery.

To try the public Ultralytics sample, save it as `data\traffic-demo.mp4` and run the command below. [Traffic demo footage](https://ultralytics.com/assets/solutions_ci_demo.mp4)

```powershell
.\.venv\Scripts\python.exe -m app.vision data\traffic-demo.mp4 --image-size 320
```

OpenCV decodes the clip and the YOLO detector locates road users. The pipeline passes consecutive frames to ByteTrack to preserve track IDs. The rule-based verifier looks for tracks approaching and then overlapping, followed by sustained low movement from a previously moving track near the contact. A disappeared track does not count as stopped. The reported confidence is the lowest relevant YOLO detection confidence. Clip offsets use frame number divided by the reported frame rate. Calibrate the thresholds in `app/vision/verification.py` on labelled footage for your camera angle. [Ultralytics tracking documentation](https://docs.ultralytics.com/modes/track/) · [OpenCV video properties](https://docs.opencv.org/4.x/d4/d15/group__videoio__flags__base.html)

Enable `--record` to write verified incidents to MySQL. Use the recording start time from the camera or clip metadata with its UTC offset. The example time below is a placeholder. A replay that produces the same event from the same file, camera ID, and start time reuses its incident record.

```powershell
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m app.vision data\traffic.mp4 --record --camera-id UUM-01 --camera-location 'UUM Main Gate' --recording-start '2026-12-17T12:30:00+08:00'
```

Append `--notify` only when running a controlled notification test with a configured Telegram bot and dashboard. The clip-start time plus the contact offset becomes the incident detection time. Verification time is recorded when the pipeline confirms the event. The initial verifier is a prototype for selected scenarios. Evaluate its precision, recall, false-positive rate, and detection latency on held-out accident and non-accident clips before making performance claims.

## Video review UI

Start the local FastAPI application with the GPU environment, then open [Video review](http://127.0.0.1:8000/review). **Latest Model** is selected by default and combines the validated mixed-collision incident verifier, matched visual and motion evidence, detailed tracking, and the car/truck-focused vehicle classifier. Earlier profiles remain available for comparison.

```powershell
.\.venv-gpu\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Choose an example recording or click **Open video**, then **Analyze recording**. The viewer supports browser-playable footage such as H.264 MP4, up to 200 MB and five minutes, at 5 FPS or higher. The local example files are `data/review-accident.mp4` and `data/review-normal.mp4`, copied from the two evaluation datasets when available.

Use the playback slider or select a verified event to review its estimated contact time. The review tracker uses YOLO11n at 1280-pixel input and ByteTrack at up to 15 observations per second, limited by the recording frame rate. Low-confidence partial boxes can recover recently occluded identities. The displayed boxes use the matched detector measurements and decoded presentation timestamps; the browser synchronizes overlays to the presented video frame. Optional motion trails show recent observed positions. Labels are placed around dense vehicle clusters, and tracking coverage is the percentage of sampled frames containing at least one tracked road user. The detailed temporal verifier uses five-Hz features derived from these same tracking observations. The previous trained v4 verifier remains available for general incident confirmation, and the detailed verifier can add a distinct event when corroborated by observed close-contact motion. The event list includes the source, estimated contact and confirmation times. The API stores uploaded clips only temporarily during analysis.

The **Track display** control defaults to six focused vehicles per frame, prioritizes incident tracks, and filters out tiny or weak detections. Select **Minimal · 3** for a sparse overlay or **All tracks** for complete inspection. These display limits apply to the video boxes and visible-track list. The analysis retains the complete tracking observations for incident verification.

### Detailed accident verification

The detailed verifier is available as `models/accident-detail-event-v2.pt` and `models/accident-detail-verifier-v2.pt`. It was trained on 25 short clips, including the annotated `ygTLvXB2H_o_01.mp4` correction example, and calibrated on a separate 12-clip validation subset. Version 2 uses actual frame presentation timestamps to support variable-frame-rate recordings. On the separate 12-clip test subset, the detailed model alone matched one accident with one unmatched alert, versus two matches and four unmatched alerts for v4. Combining v4 with detailed confirmations that have close-contact corroboration retained v4's results on the test subset. The camera-stability check and close-contact motion evidence also provide a supplementary visual collision-region marker. Local motion evidence alone does not create a verified event. The review dashboard is an offline research tool and still requires broader evaluation before its predictions can support emergency notifications.

To reproduce the trained checkpoint from the recorded tracking caches, use:

```powershell
.\.venv\Scripts\python.exe -m training.train_detail_verifier storage/detail-training-pts storage/detail-contact-eval-pts --candidate models/accident-detail-event-v3.pt --verifier models/accident-detail-verifier-v3.pt --output data/detail-verification-v3
```

## Image-based accident evidence

Dataset3 contains accident and non-accident JPEG images. The preparation command copies readable images into a local dataset, excludes exact duplicates with conflicting labels, and keeps filename-based recording groups and near-identical images together. The original files stay in the source directory. Review `preparation.json` and `manifest.csv` in the output directory for the resulting splits.

```powershell
.\.venv\Scripts\python.exe -m training.prepare_images "C:\Users\BiqqMacc\Downloads\dataset3\data" data/accident-images-v1
.\.venv\Scripts\python.exe -m training.train_images data/accident-images-v1 --image-size 320 --epochs 30 --output models/accident-image-v2.pt --report-dir data/image-training-v2
```

The training command expects the official pretrained `models/yolo11n-cls.pt` checkpoint. It uses the pretrained YOLO11n image feature extractor and trains the two-class accident/normal classification head with horizontal-flip augmentation. Image preprocessing preserves the full scene. The model and threshold are selected on validation data, and the exported checkpoint is evaluated on the test partition. To repeat training after an existing run, use new output and report paths.

The optional `models/accident-image-v2.pt` checkpoint adds visual evidence to the video review page. The purple score shows frame-level accident probability and each event displays the mean image score during its verification window. The temporal verifier determines incident confirmation. Image scores are experimental evidence because the separate image model has limited accuracy on recording-group holdouts.

Evaluate proposed image-evidence filtering against previously evaluated video incidents with the following command. It calibrates a threshold on the video validation partition only and reports its performance on the video test partition.

```powershell
.\.venv\Scripts\python.exe -m training.evaluate_image_fusion --weights models/accident-image-v2.pt --output data/image-fusion-v2
```

## Five-class vehicle tracking

The review tracker uses the existing YOLO road-user detector and ByteTrack to maintain vehicle identities. The optional `models/vehicle-types-v2.pt` checkpoint classifies each tracked vehicle crop as car, van (including passenger minivans), truck, bus or motorcycle. The original `vehicle-types-v1.pt` is available as a fallback. During offline review, the tracker combines observations over the completed track with greater weight given to clearer, larger vehicle crops. The same identity retains its assigned type across playback. Small crops without usable evidence and closely competing car/van predictions appear as unconfirmed vehicles. The dashboard displays both the vehicle-type score and the original detector confidence, plus the number of unique tracks assigned to each final type. The temporal incident verifier continues to use the detector features associated with its trained checkpoint.

The vehicle classifier was trained using Open Images bounding-box annotations. Download `class-descriptions-boxable.csv`, `validation-annotations-bbox.csv` and `test-annotations-bbox.csv` from the [Open Images V5 download page](https://storage.googleapis.com/openimages/web/download_v5.html) into `data/vehicle-open-images` and name them `classes.csv`, `validation-boxes.csv` and `test-boxes.csv` respectively. The preparation script downloads only the selected vehicle images and records source identifiers, original URLs and cropping coordinates in a manifest.

```powershell
.\.venv\Scripts\python.exe -m training.prepare_vehicles data/vehicle-open-images data/vehicle-crops-v1 --train 120 --val 25 --test 35
.\.venv\Scripts\python.exe -m training.train_vehicles data/vehicle-crops-v1 --epochs 35 --threads 4
```

The model uses a pretrained YOLO11n classification backbone with a locally trained five-class head. The source images for training, validation and testing are distinct. Reported accuracy and per-class recall measure classification of held-out annotated vehicle crops. They do not measure vehicle localization or tracking ID accuracy in traffic videos.

Version 2 adds 260 independently sourced car, van and truck crops, 52 manually corrected training crops from `ygTLvXB2H_o_01.mp4`, and simulated low-resolution training observations. The original 125-image validation and 175-image test partitions were retained. Results for the corrected recording are a training-clip regression check. Separate held-out images measure generalization. Version 2 can be reproduced using the extra training and correction folders:

```powershell
.\.venv\Scripts\python.exe -m training.train_vehicles data/vehicle-crops-v1 --extra-training data/vehicle-extra-v2 --corrections data/vehicle-corrections-v2 --low-resolution --epochs 35 --output models/vehicle-types-v2.pt --report-dir data/vehicle-training-v2
```

## Evaluate labelled clips

Create a CSV with one row per clip. Paths can be absolute or relative to the CSV. Use `accident` with the annotated contact time in seconds, or `normal` with a blank time.

```csv
path,label,accident_seconds
clips/crash.mp4,accident,4.0
clips/normal.mp4,normal,
```

```powershell
.\.venv\Scripts\python.exe -m evaluation data\vision-development.csv --output data\vision-evaluation-run.csv --match-window 1
```

The evaluator runs the same detector and verifier as preview mode, and records candidate and verified contact times in the report. It matches at most one alert per labelled crash, based on the closest contact time within the specified tolerance. Extra or off-time alerts count as unmatched. The false-positive rate uses only normal clips, and verification delay measures time on the video timeline from the annotation to confirmation. The evaluator requires a new output path for each run.

## GPU training on Windows

The GPU training commands run in a separate `.venv-gpu` environment. They have been used with the NVIDIA RTX 4050 Laptop GPU (6 GB VRAM), Python 3.13, PyTorch 2.11.0 with CUDA 12.8 and torchvision 0.26.0. Install the CUDA wheels from the official PyTorch index before installing the project dependencies.

```powershell
python -m venv .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv-gpu\Scripts\python.exe -m pip install -r requirements-vision.txt
.\.venv-gpu\Scripts\python.exe -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

Prepare the annotated synthetic road-user detection data and the complete grouped video manifest. The detector samples two annotated frames per synthetic recording. The temporal manifest uses the annotated accident timestamps from dataset2, the normal recordings from dataset1, and clip-level accident labels for dataset1 positives without timestamp annotations. Clip-level positive labels train the event model through multiple-instance learning. Precise incident verification uses footage with timestamp annotations or normal labels.

```powershell
.\.venv-gpu\Scripts\python.exe -m training.prepare_synthetic_detector "C:\Users\BiqqMacc\Downloads\dataset2" data/synthetic-detector-v1
.\.venv-gpu\Scripts\python.exe -m training.prepare_full "C:\Users\BiqqMacc\Downloads\dataset1\Video-Accident-Dataset" "C:\Users\BiqqMacc\Downloads\dataset2" data/full-video-manifest.csv
.\.venv-gpu\Scripts\python.exe -u -m training.gpu_train --run-name gpu-v1
```

The runner trains models in sequence and stores held-out evaluation results in `data/gpu-v1`. Choose `--stage heads`, `--stage detector`, `--stage full` or `--stage full-detail` to run the prepared classification and temporal heads, synthetic detector, full video temporal experiment or full detailed-tracking experiment separately. Completed stages are skipped, the detector saves epoch checkpoints, and both full temporal runs cache features for each decoded video. Use a different run name for independent experiments. Full video feature extraction and detector fine-tuning can take many hours on a laptop. The synthetic detector is an experimental checkpoint requiring real-video validation and retraining of its dependent temporal models before deployment. The original review models remain available in `models/`.

### Focused real-video GPU training

The focused manifest selects the four Dataset1 collision folders (`collision_with_motorcycle`, `head_on_collision`, `rear_collision`, `side_collision`) and Dataset2 `real_videos`. It retains Dataset1 normal recordings for false-alert training and evaluation. The manifest groups related real recordings into training, validation and test partitions. Clips with only accident-level labels contribute to multiple-instance learning for the image classifier, temporal event model and verifier. Precise timing and false-alert metrics use timestamped accident recordings and normal clips; weak labels are evaluated separately at recording level.

```powershell
.\.venv-gpu\Scripts\python.exe -m training.prepare_focused data/full-video-manifest.csv data/focused-real-manifest.csv
.\.venv-gpu\Scripts\python.exe -u -m training.prepare_focused_frames data/focused-real-manifest.csv "C:\Users\BiqqMacc\Downloads\dataset2\metadata-real.csv" data/focused-real-frames --device cuda:0
.\.venv-gpu\Scripts\python.exe -u -m training.focused_gpu --run-name focused-real-gpu-v1
```

The frame preparation step extracts annotated contact frames and pre-accident or normal frames for the image classifier. It also generates conservative road-user pseudo-labels for training videos. The vehicle classifier retains the manually labelled crop data and evaluates on independent labelled crops; the custom detector combines pseudo-labels with the existing synthetic ground-truth boxes and evaluates on separate annotated synthetic images. Pseudo-labels are experimental and may contain teacher errors. The standard temporal run processes contact-centred 10-second training windows for timestamped accidents, the first 10 seconds for normal training clips, and complete weak-label and evaluation recordings. The results for this run are stored in `data/focused-real-gpu-v1`, with new model files in `models/`. The existing checkpoints are preserved pending comparison and real-video evaluation.

The video review dashboard defaults to **Latest Model**, using `models/incident-fusion-mixed-annotations-v4.pt` and its exact evidence checkpoints together with `models/vehicle-types-car-truck-v1.pt`. Its held-out verification results are recorded in `data/incident-mixed-annotations-v4/metrics.json`. Start the dashboard with CUDA support from the project root using `.\.venv-gpu\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000`. The earlier GPU and original dashboard models remain selectable.

### Incident verification improvement with image and region annotations

Dataset3 supplies accident/normal scene labels. Dataset4 supplies accident-region bounding boxes and separate scene labels. The preparation groups augmentation variants and nearby numbered images together, then creates annotated detection and scene classification splits. The new image classifier also uses the previously prepared real-video frames. Accident-region detections and visual classification scores are combined with the existing timestamped real-video motion features to train and calibrate the fusion verifier. Source-camera metadata is unavailable for some image datasets, so independent real-video evaluation remains important.

```powershell
.\.venv-gpu\Scripts\python.exe -m training.prepare_incident_focus "C:\Users\BiqqMacc\Downloads\dataset3\data" "C:\Users\BiqqMacc\Downloads\dataset4\data" data/incident-focus-corpus-v1
.\.venv-gpu\Scripts\python.exe -u -m training.incident_focus_gpu --run-name incident-focus-gpu-v1
```

The runner saves completed stages and detector epoch checkpoints. Visual scores for each real recording are cached so the fusion stage can resume. Evaluation reports are stored in `data/incident-focus-gpu-v1`. When the fusion checkpoint and evaluation report exist, the experimental visual and motion verifier becomes selectable in video review.

## Train the experimental accident-event classifier

The first learned baseline uses Dataset 2's real-video accident timestamps and Dataset 1's normal videos. It samples at 5 FPS, extracts road-user track dynamics and frame-change features, and learns a classifier from ten observations at a time. The YOLO detector remains pretrained. Source-group selection separates real training, validation, and test footage, while the test partition uses Dataset 2's designated test splits. Prior pilot and development samples can be excluded during preparation.

```powershell
.\.venv\Scripts\python.exe -m training.prepare path\to\Video-Accident-Dataset path\to\dataset2 --output data\accident-training.csv --exclude data\vision-pilot-results.csv --exclude data\vision-development.csv
.\.venv\Scripts\python.exe -m training data\accident-training.csv --run-dir data\accident-training-run --checkpoint models\accident-event.pt
```

The training windows come from the training partition. Validation selects the accident-score threshold and number of consecutive high-scoring windows by maximizing timestamp-matched F1. The settings are frozen before test evaluation. Results include per-clip predictions and timestamp-matched precision, recall, normal-clip false-positive rate, and video-timeline confirmation delay. The small run is intended for preliminary evaluation. The classifier's scores require calibration on a larger and more representative dataset.

For the locally trained v1 checkpoint, preview the original score-only verifier with the following command. It prints learned events and the number of processed windows.

```powershell
.\.venv\Scripts\python.exe -m training.predict data\traffic-demo.mp4 --baseline
```

This experimental preview performs local inference with the same detector and feature settings used during training. Use the reported held-out metrics when deciding whether to integrate the learned model into the incident workflow.

## Train and calibrate incident verification

The second model learns whether a candidate is consistent with an accident using recent motion and four follow-up observations. It is trained on labelled contact windows, normal traffic, and high-scoring off-time windows before and after crashes. A confirmed event requires corroboration around a local score peak. The refined episode policy also requires five consecutive quiet observations before it can confirm another event and applies a cooldown selected on validation footage.

The saved evaluation manifests separate the training, validation, and fresh test footage for each version. Episode calibration requires validation recall at least as high as the original verifier, fewer unmatched alerts, and a normal-clip false-positive rate at or below the original verifier. It prioritizes a reduction of at least 35% in unmatched alerts. To reproduce the experiments from those manifests, run the following commands with new output destinations if the original reports already exist.

```powershell
.\.venv\Scripts\python.exe -m training.verify data\verification-v2.csv --cache-dir data\accident-training-v1\features --run-dir data\verification-run --checkpoint models\accident-verifier-v2.pt
.\.venv\Scripts\python.exe -m training.refine_verification data\verification-v4.csv --cache-dir data\accident-training-v1\features --run-dir data\episode-run --checkpoint models\accident-verifier-v4.pt
```

The learned preview uses the locally calibrated v4 verifier by default. Use `--baseline` for the original v1 score-only stage or `--verifier models/accident-verifier-v2.pt` for the earlier confirmation stage.

```powershell
.\.venv\Scripts\python.exe -m training.predict data\traffic-demo.mp4
```

The comparison reports distinguish unmatched alerts across all test clips from false-positive rate on normal clips. Confirmation delay is measured on the video timeline. The learned preview is an offline experiment while detection reliability is evaluated.

## Verify startup

Keep Uvicorn running and use another PowerShell window to check the API.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/health/db
```

`/health` checks that the API is responding. `/health/db` runs a connection check and returns `{"status":"ok"}` on success or HTTP 503 when MySQL is unavailable or disabled. The API can start with `RESQVISION_DB_USER` unset. Use `alembic current --check-heads` to check the schema revision. Open [the API documentation](http://127.0.0.1:8000/docs) in your browser.

## Run tests

Install the test dependencies and run the suite. The API, configuration, and Telegram transport tests run without MySQL. The integration tests run when `RESQVISION_TEST_DATABASE_URL` is set. All Telegram responses in tests are mocked.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest tests -q
```

To run the integration tests, create a separate, empty schema and grant access to your local test account. The tests migrate, downgrade, and clean up the schema they create. The schema name must end in `_test`.

```sql
CREATE DATABASE resqvision_test CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci;
GRANT SELECT, INSERT, UPDATE, DELETE, CREATE, ALTER, INDEX, DROP, REFERENCES
    ON resqvision_test.* TO 'resqvision'@'localhost';
```

```powershell
$env:RESQVISION_TEST_DATABASE_URL = 'mysql+pymysql://resqvision:replace-with-your-local-password@127.0.0.1:3306/resqvision_test?charset=utf8mb4'
.\.venv\Scripts\python.exe -m pytest tests -q
Remove-Item Env:RESQVISION_TEST_DATABASE_URL
```

Percent-encode reserved characters in the test URL's username or password. The application settings accept a password directly through `RESQVISION_DB_PASSWORD`. [SQLAlchemy connection URL reference](https://docs.sqlalchemy.org/en/20/core/engines.html#escaping-special-characters-such-as-at-signs-in-passwords)

## Project layout

```text
ResQVision_V1/
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── db/
│   │   ├── models.py
│   │   └── session.py
│   ├── incidents/
│   ├── notifications/
│   ├── review/
│   ├── vision/
│   └── main.py
├── docs/
│   └── requirements.md
├── evaluation/
├── training/
├── migrations/
│   └── versions/
├── tests/
├── alembic.ini
├── .env.example
├── .gitignore
├── README.md
├── requirements-dev.txt
├── requirements-vision.txt
└── requirements.txt
```
