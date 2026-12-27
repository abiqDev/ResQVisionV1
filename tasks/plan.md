# ResQVision model improvement plan

## Objective

Improve the existing GPU-trained models against their independent evaluation sets. The targets below are proposed FYP research goals, not guarantees of emergency-response readiness. Select configurations using training and validation data. Keep the test recordings and images for reporting and obtain a new independent real-camera test set before the final FYP evaluation.

## Targets and measurement

| Component | Current result | Target | Evaluation |
|---|---:|---:|---|
| Road-user YOLO | 51.3% mAP50 | 75% | Box-labeled held-out footage, with per-class AP and small-object AP |
| Accident-region YOLO | 34.7% mAP50 at 832px on real footage (35.8% at 960px) | 75% | Real Dataset2 region annotations and separate Dataset4 holdout |
| Vehicle type classifier | 82.6% accuracy | 90% | Original and new held-out crops, separately and combined |
| Car / truck recall | 80.9% / 75.6% | 90% / 85% | Per-class recall with fixed held-out crop sets |
| Accident image classifier | 80.0% real-frame accuracy | 85% | Source-specific held-out images plus balanced accuracy |
| Accident candidate recall | 93.2% | 90% | Candidate within one second of the actual contact |
| Verified incident precision / recall | 43.4% / 28.1% | 80% / 85% | Event matching within one second on real held-out recordings |
| Normal-recording false-positive rate | 0 of 117 clips (0.0%) | At most 5% | Normal clips and false alerts per hour of long video |
| ByteTrack identity consistency | 65.4% IDF1 (four synthetic recordings) | 80% IDF1 | Ground-truth object identities and temporal boxes |

## Ordered improvement strategy

1. Audit identical validation recordings and original crop test sets. Quantify missed recordings, timing errors, repeated alerts, class confusions, and threshold tradeoffs. Establish whether scores and episode selection can reach the target before retraining.
2. Improve incident decisions first. Train a contact-timing and follow-up ranker from the existing detailed motion and visual caches with precisely timestamped positives, difficult normal windows, and hard competing peaks from accident videos. Use longer causal motion history and changes in accident-region evidence. Use validation to select an event policy with a false-alert budget and report strict timing results on the fixed test set.
3. Improve image and region evidence. Fine-tune feature layers instead of relying entirely on frozen heads. Dataset2 has actual collision-frame boxes; add those real-camera annotations and pre-contact negatives to the Dataset4 accident-region detector, preserving recording-level splits. Keep the image classifier and localized evidence independently measurable.
4. Improve road-user detection and tracking together. Audit small-object and rare-class labels in the available synthetic annotations. Train at a suitable higher input resolution with more independently sampled frames and verified real-camera vehicle boxes. Establish IDF1 using synthetic object identities, calibrate association thresholds on a validation set, and collect real-camera track annotations before claiming real-world tracking performance.
5. Improve vehicle classes. Compare existing classifier predictions on the same validation crops, calibrate a class-aware score fusion or fine-tune a balanced model with additional manually labeled car, truck and van crops. Include distant and occluded vehicles and keep the original five-class labels.
6. Evaluate the complete pipeline. Only replace the default models after independent evidence demonstrates better performance at the chosen operating thresholds. Preserve model-specific detector and feature compatibility. Measure verification precision, recall, false positives per hour, event timing errors, and processing latency on realistic uninterrupted footage.

## Dependencies and limitations

- Incident fusion can be improved quickly with the saved real-video motion and visual feature caches.
- Dataset2's annotated accident regions are distinct from individual vehicle bounding boxes. Use accident regions for localization; reliable road-user training requires correctly labeled road-user boxes.
- Dataset4 contains accident regions plus broad road-user categories, and the new vehicle dataset has image-level class labels. These do not provide complete five-class traffic-camera detection annotations or real-camera track identities.
- Some image datasets lack recording provenance. Exact duplicate and source-group checks reduce leakage but cannot prove independence across the different datasets.
- The existing repeated FYP holdouts are useful for regression comparison. A fresh independent test set is necessary for final claims after repeated model development.

## Initial audit and experiments

- The fusion verifier missed 79 of 221 test accident clips completely and produced alerts at the wrong time in another 85. Candidate recall on validation reached 96.5% at threshold 0.4, indicating that final decision timing and false-alert rejection are major bottlenecks.
- A contact-time ranker trained on cached motion and visual features reached 95.0% candidate recall, 27.1% verified recall, 20.9% precision, and 7.7% normal-recording false-positive rate on the fixed test recordings. It remains experimental because precision decreased compared with the existing fusion verifier.
- A validation-selected vehicle ensemble reached 83.6% combined test accuracy, but car recall decreased from 80.9% to 76.4%. Keep the existing car/truck classifier and collect stronger real-camera labels for the next fine-tuning experiment.
- A four-recording synthetic test pilot measured 65.4% IDF1 and 63.2% class-aware IDF1. The small pilot establishes a baseline rather than final tracking performance.
- The prepared synthetic detector training and test sets contain no labeled vans. Rare road-user classes also have substantially fewer boxes than cars. Obtain real five-class bounding boxes and sample more independently annotated frames before claiming improved real-domain detection.
- The accident-region detector achieved 83.1% mAP50 on Dataset4 but only 4.7% on the held-out Dataset2 collision frames at 640px. This direct domain-transfer test identifies the immediate visual-evidence bottleneck. The new real-region dataset supplies 1,518 labeled training accidents, 2,673 real normal training frames, 810 validation images and 603 test images. Higher-resolution real-region refinement is the next experiment, followed by fusion retraining only if real validation improves.

## Incident verification annotation and training roadmap (27 December 2026)

The leading evaluated verifier is `models/incident-fusion-mixed-annotations-v3.pt`. It detected candidates near 206 of 221 annotated accident times, verified 62 and generated 81 unmatched alerts. The independent normal subset contained 117 clips and zero false-alert clips. The early-history experiment verified six of 12 newly timed held-out accidents, compared with three for the mixed model, while its overall recall declined to 24.4%. Keep both reports for subsequent comparisons.

### 1. Expand precise collision timing and difficult negative examples

- Review the existing Dataset1 annotation CSV and use the focused manifest to identify training recordings. The current CSV has 126 impact times, comprising 100 training, 14 validation and 12 test recordings.
- Aim for an initial balanced set of 200 precisely timed training recordings. Add approximately five side collisions, 34 rear collisions, 30 head-on collisions and 31 motorcycle collisions to the existing training set. Adjust the counts based on errors and usable recordings.
- Enter the first physical contact in `accident_seconds`. `accident_frame` is optional. Record uncertainty in `notes` and leave the timing blank until it can be reviewed. Keep the initial impact as the primary timestamp for clips with multiple collisions.
- Review an initial 100 difficult normal clips and training/validation false candidates. Record near misses, abrupt braking, close passes, stopped traffic, camera motion, shadows, occlusions and wrong-time peaks in the notes. Use representative long normal recordings for false alerts per hour.
- Train temporal heads with precisely timed positives, pre-contact and wrong-time negative windows, episode ranking and follow-up evidence. Compare full and partial history using the same validation recordings. Calibrate to candidate recall of at least 90% and normal-video false alerts of at most 5%, then maximize verified-event performance. Preserve the original held-out benchmark for reporting.

### 2. Improve real accident-region localization

Dataset4 collision boxes have a median area of 9.04% of their images. Real Dataset2 accident boxes have a median area of 0.79%. The joint Dataset4 experiment reached 79.2% mAP50 on Dataset4 but 32.3% on real test frames. Prioritize real collision boxes from different camera viewpoints.

- Begin with the already timed training videos. At first impact, draw a tight rectangle around the relevant accident region, consistent with the verified Dataset2 region annotations. Include all visible collision regions. Normal traffic frames have no accident-region boxes.
- Add examples of tiny or partly occluded collisions, motorcycle impacts, moving cameras, rain and night traffic. Expand from an initial 100 annotated regions toward 300–500 representative real regions if validation indicates a need for additional coverage. Keep nearby frames from the same recording in the same split.
- Fine-tune at an input resolution that preserves small regions, compare zoom-crop or tiled inference, and evaluate on real validation boxes before regenerating motion/visual evidence. Measure mAP50, recall, and small-region performance on the fixed real test frames. Target 75% real mAP50.

### 3. Improve visual accident classification

- Label actual accident appearance and ordinary traffic separately across cameras and lighting. Use precisely timed video frames, clearly labeled accident images, and reviewed difficult negative frames. Review pre-impact frames for visible accident evidence before labeling them normal.
- Prioritize visually confusing normal scenes. The current image classifier has 97.1% accident recall and 60.1% normal specificity on 823 real video frames. Add reviewed examples of overlapping vehicles, congestion, parking, near misses and glare to improve normal-scene recognition.
- Balance label and data-source coverage during feature fine-tuning. Use validation to select the checkpoint and operating threshold. Target at least 85% real-frame accuracy and report balanced accuracy, accident recall and normal specificity alongside it.

### 4. Improve road-user detection and ByteTrack association

- Begin with 300 representative real-camera frames from different training recordings. Draw individual visible road-user boxes and assign car, van, truck, bus, motorcycle, person or bicycle, using the detector's existing class names. Prioritize distant, occluded and closely spaced road users. The prepared synthetic detector corpus has zero labeled vans.
- Expand to more frames and rare classes according to validation errors. Fine-tune YOLO with the correctly labeled real frames and authentic synthetic boxes, compare per-class and small-object AP, and target at least 75% mAP50 on independent real footage.
- Annotate persistent object identities across at least 20 initial short sequences, including occlusion and intersection crossings. Use a consistent frame sampling rate for predicted and reference boxes. Keep the same identity for the same identifiable road user over time.
- Tune ByteTrack detection confidence, matching and track-buffer settings on validation clips. Evaluate IDF1, class-aware IDF1 and identity switches on separate annotated clips. Target at least 80% IDF1. Regenerate model-dependent motion features whenever the detector or tracking profile changes.

### 5. Integrate and verify the complete pipeline

- Compare compatible combinations of the selected road-user detector, tracker, visual classifier, region detector and temporal heads. Preserve each checkpoint's preprocessing and training compatibility. Use labeled validation events to select the final operating policy.
- Evaluate event matching within one second. On the existing 221-accident, 117-normal benchmark, the targets imply at least 188 correctly timed accidents and at most five alarmed normal clips. At 188 matched alerts, 80% precision permits at most 47 unmatched alerts.
- Run a fresh independent test with continuous real footage and varied crash types, measuring latency, missed incidents, duplicate/wrong-time alerts and alerts per hour. The numerical targets are proposed FYP goals. Label quantities above are initial experimental budgets, and validation diagnostics determine subsequent collection needs.

See [todo.md](todo.md) for the implementation and evaluation checkpoints.
