# ResQVision requirements and module mapping

## Scope and objectives

ResQVision is a Universiti Utara Malaysia (UUM) final year project prototype. It analyses live or recorded road footage, checks potential accidents against multiple indicators, records verified incidents, and alerts designated personnel. Road monitoring personnel review incidents in an authorised web dashboard. Emergency response coordinators use the alerts to assess what action to take.

1. **Objective i** detects potential accidents involving vehicles or pedestrians in selected accident and non-accident scenarios.
2. **Objective ii** records verified incidents, exposes them to authorised users, and notifies designated recipients.
3. **Objective iii** evaluates detection performance and reliability on held-out footage using precision, recall, false-positive rate, and detection latency.

The design divides the system into accident detection, incident management, and dashboard subsystems. In the planned flow, OpenCV prepares frames for YOLO detection and ByteTrack tracking. The verification module decides which events can become incidents. MySQL stores verified incidents before the notification module sends a Telegram alert. If alert delivery fails, the incident remains available in the dashboard. Footage quality, camera angles, lighting, and occlusion limit how broadly the evaluation results apply.

## Phase 1 scope

Both PDFs place requirements analysis in academic Phase 1. The requested Phase 1 implementation also included the FastAPI scaffold and a startup smoke test.

## Phase 2 persistence scope

The requested Phase 2 implementation brings MySQL persistence forward from academic Phase 3. It adds the database session lifecycle and migrations for authorised account storage (`RQV_01_01`, `RQV_11_01`), incident fields and persistence (`RQV_05_01`–`RQV_05_03`), and notification records linked to incidents (`RQV_07_03`). The application work that produces and uses those records, including hashing passwords when accounts are provisioned, belongs to the corresponding feature modules.

Verification covers migration upgrades and downgrades, model and schema agreement, committed record retrieval, constraints, and a live connection through `/health/db`.

## Telegram notification scope

The internal incident service records verified events before triggering Telegram delivery (`RQV_04_05`, `RQV_07_01`). The alert includes the incident ID, detection time, camera, confidence, and dashboard link (`RQV_07_02`, `RQV_07_03`). MySQL records delivery outcomes and serializes concurrent claims for the same incident. Mocked tests cover verification, message contents, rejected and unconfirmed sends, and duplicate suppression. The video CLI can opt into alert delivery for verified events. The dashboard route remains a planned integration point.

## Recorded video pipeline scope

The recorded-video runner decodes footage with OpenCV, detects road users with YOLO, and tracks them with ByteTrack (`RQV_02`, `RQV_03`). The rule-based verifier checks approach, overlap, and observed motion after contact (`RQV_04_01`–`RQV_04_05`). Preview is the default. With recording enabled, only verified events reach MySQL, and Telegram delivery is separately enabled. Live camera input and evaluation on the selected labelled dataset are later work.

## Academic project phases

| Phase | Work |
| --- | --- |
| 1 | Map the requirements, define module boundaries, and verify the local API scaffold. |
| 2 | Prepare labelled footage, build and evaluate the preliminary computer vision pipeline, and refine the low-fidelity dashboard design. |
| 3 | Integrate tracking and incident verification, MySQL, authorised dashboard access, and Telegram delivery. |
| 4 | Evaluate the integrated prototype on held-out scenarios. Test functional flows, timing, reliability, access, and usability. |

### Phase 1 acceptance checks

- Confirm the mapping against Tables 2 and 3 and account for all 44 IDs and priorities.
- Start Uvicorn with `app.main:app` and check that `/`, `/health`, `/docs`, and `/openapi.json` respond successfully.
- Check that the service starts with default settings and that the application name can be set from `.env` or the process environment.

## Planned module boundaries

| Path | Responsibility |
| --- | --- |
| `app/main.py`, `app/config.py` | FastAPI entry point, environment configuration, and database connectivity check. |
| `app/vision/` | Accident detection subsystem. OpenCV input and frame preparation, YOLO inference, ByteTrack track history, candidate event detection, and verification. |
| `app/incidents/`, `app/db/`, `migrations/` | Incident management and MySQL persistence. Store verified incidents and link any available evidence. The database package owns shared connection code, and migrations own schema changes. |
| `app/notifications/` | Build Telegram messages from saved incidents, send them to designated recipients, and track delivery outcomes. |
| `app/auth/`, `app/dashboard/` | Dashboard subsystem. Account and session handling, protected incident review routes, and dashboard HTML, CSS, and JavaScript under `templates/` and `static/`. |
| `evaluation/` | Offline dataset preparation, model experiments, and controlled evaluation against labelled footage. |
| `tests/` | Automated requirements and integration checks as the modules are implemented. |
| `data/`, `models/`, `storage/` | Local footage and datasets, trained weights, and private incident evidence. |

Create each planned directory when its first module or artifact is needed. Keep camera processing independent of dashboard request handlers. Keep incident evidence outside the dashboard's public static directory.

## Functional requirements

The requirement IDs and priorities follow Tables 2 and 3 of the project design. M means mandatory, D means desirable, and O means optional. The verification column describes how each requirement can be checked once implemented.

| ID | Priority | Requirement | Planned module | Verification |
| --- | :---: | --- | --- | --- |
| `RQV_01_01` | M | Support authorised dashboard accounts. | `app/auth/`, `app/db/` | Provision an authorised test account and confirm it can sign in. |
| `RQV_01_02` | M | Accept username and password login. | `app/auth/`, `app/dashboard/` | Sign in through the browser with valid credentials. |
| `RQV_01_03` | M | Verify credentials against stored user data. | `app/auth/`, `app/db/` | Check that valid stored credentials succeed and incorrect credentials fail. |
| `RQV_01_04` | M | Show an error when credentials are invalid. | `app/auth/`, `app/dashboard/` | Submit invalid credentials and check the login page for an error. |
| `RQV_01_05` | M | Redirect authenticated users to the dashboard. | `app/auth/`, `app/dashboard/` | Verify the destination after successful sign-in. |
| `RQV_01_06` | D | Allow users to log out. | `app/auth/`, `app/dashboard/` | Sign out and confirm the previous session can no longer open the dashboard. |
| `RQV_02_01` | M | Accept live or recorded camera footage. | `app/vision/` | Run the input pipeline with both a live source and a recorded clip. |
| `RQV_02_02` | M | Extract frames with OpenCV. | `app/vision/` | Verify decoded frames from known footage. |
| `RQV_02_03` | M | Prepare frames before detection, including resizing where needed. | `app/vision/` | Inspect the dimensions and format of the frames supplied to the detector. |
| `RQV_03_01` | M | Use YOLO to detect vehicles and other relevant road users in each processed frame. | `app/vision/` | Check detections against annotated vehicle and pedestrian frames. |
| `RQV_03_02` | M | Use ByteTrack to follow detected vehicles across frames. | `app/vision/` | Check track continuity in labelled sequences. |
| `RQV_03_03` | M | Assign an ID to each tracked vehicle. | `app/vision/` | Check IDs on simultaneous tracks and later frames. |
| `RQV_03_04` | M | Monitor vehicle motion over time. | `app/vision/` | Inspect per-track motion through successive frames. |
| `RQV_04_01` | M | Identify candidate accidents involving vehicles or pedestrians. | `app/vision/` | Run labelled collision footage and inspect candidate events. |
| `RQV_04_02` | M | Analyse tracked movements using rules or a trained event classifier. | `app/vision/` | Feed labelled motion sequences and inspect the event decisions. |
| `RQV_04_03` | M | Assign detection confidence to every candidate event. | `app/vision/` | Check that every candidate includes an event-level confidence value. |
| `RQV_04_04` | M | Check each candidate against multiple indicators. | `app/vision/` | Exercise the verification rules with collision and look-alike traffic events. |
| `RQV_04_05` | M | Reject candidates that fail verification before recording or alerting. | `app/vision/`, `app/incidents/`, `app/notifications/` | Confirm a rejected candidate creates zero incident records and zero notifications. |
| `RQV_04_06` | O | Estimate incident severity where supported. | `app/vision/`, `app/incidents/` | Verify that supported estimates can be recorded and other incidents still save. |
| `RQV_05_01` | M | Record detection time, camera location or identifier, and confidence for each verified incident. | `app/incidents/` | Compare stored fields with the verified event. |
| `RQV_05_02` | M | Persist incident records in a database. | `app/incidents/`, `app/db/` | Save an incident and query it from MySQL in a new connection. |
| `RQV_05_03` | D | Save available video evidence with the incident. | `app/incidents/`, `storage/` | Verify that the saved evidence resolves to the correct incident. |
| `RQV_06_01` | M | Provide an authorised web dashboard. | `app/dashboard/`, `app/auth/` | Sign in as a road monitoring user and open the dashboard. |
| `RQV_06_02` | M | List detected incidents. | `app/dashboard/`, `app/incidents/` | Compare the displayed list with stored verified incidents. |
| `RQV_06_03` | M | Show time, camera location or identifier, and confidence for a selected incident. | `app/dashboard/`, `app/incidents/` | Open an incident and compare its displayed fields with MySQL. |
| `RQV_06_04` | M | Let users review previously recorded incidents. | `app/dashboard/`, `app/incidents/` | Open history and locate a previously saved incident. |
| `RQV_06_05` | D | Display associated evidence where available. | `app/dashboard/`, `app/incidents/` | Open one incident with evidence and one without it. |
| `RQV_06_06` | M | Restrict the dashboard and incident records to authorised users. | `app/auth/`, `app/dashboard/`, `app/incidents/` | Check that anonymous and unauthorised users cannot access protected pages or records. |
| `RQV_07_01` | M | Automatically notify designated recipients when an accident is verified. | `app/notifications/`, `app/incidents/` | Verify that a recorded test incident triggers an alert to a designated test recipient. |
| `RQV_07_02` | M | Include detection time, camera location or identifier, and confidence in the message. | `app/notifications/` | Compare the Telegram message fields with the saved incident. |
| `RQV_07_03` | D | Link the notification to its stored incident. | `app/notifications/`, `app/incidents/` | Resolve the notification's incident reference to the correct record. |

## Non-functional requirements

| ID | Priority | Requirement | Planned module | Verification |
| --- | :---: | --- | --- | --- |
| `RQV_08_01` | M | Measure precision, recall, false-positive rate, and detection latency on selected scenarios. | `evaluation/`, `app/vision/`, `app/incidents/` | Compare outcomes on held-out clips with ground truth and measure elapsed time from first visible accident to incident recording. |
| `RQV_08_02` | M | Load the dashboard within 3 seconds. | `app/dashboard/`, `app/db/` | Time browser page loads under documented test conditions. |
| `RQV_08_03` | M | Send a notification within 10 seconds of verification. | `app/notifications/`, `app/incidents/` | Measure verification-to-send time with the configured Telegram service available. |
| `RQV_09_01` | M | Allow at most one crash per 10 hours of continuous operation. | Application runtime, `evaluation/` | Count crashes during a continuous 10-hour run. |
| `RQV_09_02` | M | Resume normal operation after a crash and retain previously stored incidents. | Application runtime, `app/incidents/`, `app/db/` | Force a failure, verify restart and normal operation, and compare committed records. |
| `RQV_09_03` | M | Reduce false-positive alerts through incident verification. | `app/vision/`, `evaluation/` | Compare the false-positive rate with and without multiple-indicator verification on the same footage. |
| `RQV_10_01` | M | Open incident details within 3 clicks after login. | `app/dashboard/` | Count clicks from the post-login page to incident details. |
| `RQV_10_02` | D | Let users with basic computer skills navigate without a tutorial. | `app/dashboard/` | Observe representative users finding incidents and history without guidance. |
| `RQV_11_01` | M | Store password hashes in the database. | `app/auth/`, `app/db/` | Check a test account's stored credential and verify login against the hash. |
| `RQV_11_02` | M | Require login for incident records and video evidence. | `app/auth/`, `app/incidents/`, `app/dashboard/` | Request incident and evidence URLs without a session and confirm access is blocked. |
| `RQV_11_03` | D | Automatically log users out after 10 minutes of inactivity. | `app/auth/` | Leave a session idle for 10 minutes and confirm that login is required again. |
| `RQV_11_04` | D | Trigger a security prompt after 3 failed login attempts. | `app/auth/`, `app/dashboard/` | Submit three failed attempts and check for the prompt. |
| `RQV_12_01` | M | Make the dashboard usable in a standard browser. | `app/dashboard/` | Run login and incident review workflows in standard browsers. |

## Source decisions

- `Proposal_Abiq_307895.pdf`, §§4–5, 7–8.1, defines the objectives, prototype scope, methodology, and deliverables. Its Gantt charts contain cybersecurity tasks that the adjacent text flags for replacement. The phase outline uses the written methodology and the project design's project flow.
- `FYP_ProjectDesign_ABIQ_Latest.pdf`, §3, Tables 2–4, lists 31 functional and 13 non-functional requirements (36 M, 7 D, 1 O). §§3.1–3.5 describe subsystem responsibilities and dashboard prototypes. §4 supplies the evaluation design. The mapping follows the M priority shown in Table 3 for `RQV_09_01`, whose description uses “should”.
- The requested technology choices fix FastAPI and MySQL where the PDFs offer alternatives, and select Telegram as the notification service. The prototype screens inform the later dashboard design.
