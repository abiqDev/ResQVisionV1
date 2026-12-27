# ResQVision target-accuracy experiments

## 1. Audit the existing models

- [x] Compare the previous verifier and fusion verifier on the same validation recordings, including timing error, duplicate alerts and missed accidents.
- [x] Evaluate both vehicle classifiers on the same validation crops and measure class-specific errors.
- [x] Audit road-user annotation class coverage and synthetic tracking identities.

Verification: save measured baseline and validation diagnostics in `data/target-accuracy-audit/`.

## 2. Incident event timing and verification

- [x] Train a timing-focused model from cached real-video windows with hard-negative and within-recording ranking supervision.
- [x] Calibrate episode thresholds on validation for precision, recall and false-positive budget.
- [x] Evaluate the selected model on the fixed independent test recordings.

Pilot results: candidate recall 95.0%, verified recall 27.1%, precision 20.9%, normal false-positive rate 7.7%. Better candidate coverage and normal-traffic filtering; precision remains below the existing fusion verifier.

- [x] Fine-tune and calibrate with 100 manually timed training videos across four collision categories. Keep 26 annotated recordings in validation/test. Current selected verifier: candidate recall 93.2%, verified recall 28.1%, precision 43.4%, zero false alerts in 117 normal test clips.
- [x] Train partial history using all 100 timed training recordings. Six of 12 newly timed test collisions matched instead of three, with 24.4% recall on the overall benchmark.
- [ ] Extend the timed training set toward 200 clips with 50 in each collision category. Review hard-negative windows and approximately 100 difficult normal clips; preserve the existing partitions.
- [ ] Train temporal timing and follow-up heads on the expanded annotations. Compare full and partial history, validate event-policy calibration, and report precision, recall and false-alert rate on the same holdouts.

Dependencies: task 1.

## 3. Visual accident evidence

- [x] Prepare Dataset2 collision-frame accident boxes and grouped train/validation/test splits alongside Dataset4.
- [x] Fine-tune the first real-region checkpoint on Dataset2: real test mAP50 improved from 4.9% to 34.7% at 832px. Complete matched visual-motion fusion training.
- [x] Complete the second video refinement in `data/video-refinement-v2/`, including higher-resolution frames and additional negatives. Earlier image and region models were retained based on validation.
- [x] Train Dataset4 joint region refinement and Dataset3-focused image classification. Real-frame image accuracy reached 80.0%; joint Dataset4 region localization reached 79.2% on its Dataset4 holdout and 32.3% on real test frames.
- [ ] Label the first 100 real accident regions at actual impact and add more small or obscured examples based on measured errors. Compare real-region mAP50 against the 75% target.
- [ ] Review difficult normal frames and additional collision images, then fine-tune the scene classifier toward 85% real-frame accuracy; measure specificity and balanced accuracy.
- [ ] Check per-source image accuracy and region mAP before reusing the visual features in verification.

Dependencies: task 1.

## 4. Vehicle classification

- [x] Evaluate an ensemble or class-aware reweighting on validation, preserving all five vehicle classes.
- [ ] Fine-tune with focused real-camera car, truck and van examples if validation errors remain high.
- [ ] Compare recall and accuracy on both original and new held-out crop datasets.

Dependencies: task 1.

## 5. Road-user detection and tracking

- [ ] Label approximately 300 initial representative real traffic frames, including rare classes, small vehicles and occlusion. Preserve camera/recording groups.
- [x] Measure a synthetic held-out IDF1 pilot against annotated object identities (65.4% on four test recordings).
- [ ] Label consistent object identities on approximately 20 short real video sequences. Tune association on separate validation clips and expand the identity benchmark.
- [ ] Evaluate higher-resolution detection, small-object AP and IDF1 on independent footage.

Dependencies: task 1; real-camera labels for final deployment-domain measurement.

## 6. Final system evaluation

- [ ] Compare all proposed models to the stated targets on new independent real-camera recordings.
- [ ] Verify the selected detector/temporal-model pair, dashboard behavior and processing latency.
- [ ] Record remaining limitations and only promote the best evaluated configurations.

Dependencies: tasks 2–5.
