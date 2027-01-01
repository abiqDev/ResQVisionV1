"use strict";

const $ = id => document.getElementById(id);
const video = $("video"), overlay = $("overlay"), timeline = $("timeline");
const seek = $("seek"), sampleSelect = $("samples"), fileInput = $("video-file");
let samples = [], source = null, result = null, busy = false, objectUrl = null;
let animation = 0, lastTracks, presentedTime = null;
let trackEvidence = new Map();

function timeLabel(seconds, fraction = false) {
  const time = Math.max(0, Number(seconds) || 0);
  const minutes = Math.floor(time / 60).toString().padStart(2, "0");
  const whole = Math.floor(time % 60).toString().padStart(2, "0");
  return `${minutes}:${whole}${fraction ? `.${Math.floor((time % 1) * 10)}` : ""}`;
}

function percent(score) {
  return score == null ? "—" : `${Math.round(score * 100)}%`;
}

function message(text, state = "") {
  $("message").className = `message ${state}`;
  $("message").lastElementChild.textContent = text;
}

function setBusy(active) {
  busy = active;
  $("analyze").disabled = active || !source;
  $("open-file").disabled = active;
  sampleSelect.disabled = active || !samples.length;
  $("model-profile").disabled = active;
  $("analyze").textContent = active ? "Analyzing…" : "Analyze recording";
}

function latestIndex(points, seconds) {
  if (!points.length || points[0].time > seconds) return -1;
  let low = 0, high = points.length - 1;
  while (low < high) {
    const middle = Math.ceil((low + high) / 2);
    if (points[middle].time <= seconds) low = middle;
    else high = middle - 1;
  }
  return low;
}

function latest(points, seconds) {
  return points[latestIndex(points, seconds)] || null;
}

function clearResult() {
  result = null;
  lastTracks = undefined;
  trackEvidence.clear();
  for (const id of ["total-frames", "total-tracks", "total-candidates", "total-events"]) $(id).textContent = "—";
  $("coverage-detail").textContent = "Frames with road-user tracks";
  $("track-summary-detail").textContent = "Across the recording";
  $("tracking-detail").hidden = true;
  $("contact-panel").hidden = true;
  $("contact-list").replaceChildren();
  $("model-label").textContent = "YOLO11 · ByteTrack";
  $("vehicle-type-summary").hidden = true;
  $("vehicle-type-counts").replaceChildren();
  $("image-score-panel").hidden = true;
  $("image-legend").hidden = true;
  $("event-count").textContent = "0";
  $("event-list").replaceChildren(emptyParagraph("Confirmed events will appear here."));
  $("chart-empty").hidden = false;
  $("candidate-threshold").style.display = "none";
  $("verification-threshold").style.display = "none";
  $("candidate-caption").textContent = "Detection threshold";
  $("verification-caption").textContent = "Follow-up evidence threshold";
  $("markers").replaceChildren();
  updatePlayhead();
  drawChart();
}

function emptyParagraph(text) {
  const element = document.createElement("p");
  element.className = "empty-list";
  element.textContent = text;
  return element;
}

function selectSource(next) {
  if (busy) return;
  video.pause();
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = null;
  presentedTime = null;
  source = next;
  clearResult();
  if (!source) {
    video.removeAttribute("src");
    video.load();
    $("source-name").textContent = "Choose a video";
    $("recording-title").textContent = "Recording preview";
    $("recording-detail").textContent = "Select a recording";
    $("empty-player").hidden = false;
    message("Choose a recording to begin analysis.");
  } else {
    if (source.file) objectUrl = URL.createObjectURL(source.file);
    video.src = objectUrl || source.url;
    $("source-name").textContent = source.name;
    $("recording-title").textContent = source.name;
    $("recording-detail").textContent = "Loading recording…";
    $("empty-player").hidden = true;
    message("Recording selected. Analyze to generate tracks and verification results.");
  }
  $("play").disabled = true;
  $("seek").disabled = true;
  $("fullscreen").disabled = true;
  setBusy(false);
}

async function analyze() {
  if (!source || busy) return;
  setBusy(true);
  clearResult();
  message("Analyzing road users, motion and accident events…", "loading");
  const started = Date.now();
  const interval = setInterval(() => {
    message(`Analyzing road users and verification evidence… ${Math.round((Date.now() - started) / 1000)}s`, "loading");
  }, 1000);
  try {
    const endpoint = source.id ? `/api/review/samples/${encodeURIComponent(source.id)}/analyze` : "/api/review/analyze";
    const modelProfile = $("model-profile").value;
    const response = await fetch(`${endpoint}?model_profile=${encodeURIComponent(modelProfile)}`, {method: "POST", body: source.file || null});
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Analysis request failed.");
    result = data;
    trackEvidence = summarizeTrackEvidence(result.frames);
    $("total-frames").textContent = percent(result.tracking_coverage);
    $("coverage-detail").textContent = `${result.tracked_frames} of ${result.sampled_frames} sampled frames`;
    $("tracking-detail").textContent = `Tracking ${result.tracking_image_size}px · ${result.tracking_fps} fps`;
    $("tracking-detail").hidden = false;
    $("model-label").textContent = `${result.detector_model || "YOLO11"} · ByteTrack · ${result.verification_model || "Verifier v4"}${result.device === "cuda:0" ? " · GPU" : ""}`;
    $("vehicle-type-summary").hidden = !result.vehicle_type_model;
    for (const [key, label] of [["car", "Car"], ["van", "Van"], ["truck", "Truck"], ["bus", "Bus"], ["motorcycle", "Motorcycle"], ["vehicle", "Unconfirmed"]]) {
      const cell = document.createElement("div"), name = document.createElement("span"), count = document.createElement("strong");
      name.textContent = label;
      count.textContent = result.vehicle_type_counts?.[key] ?? 0;
      cell.append(name, count);
      $("vehicle-type-counts").append(cell);
    }
    $("image-score-panel").hidden = !result.image_model;
    $("image-legend").hidden = !result.image_model;
    $("image-caption").textContent = result.image_model || "Frame-level accident classifier";
    $("total-tracks").textContent = result.tracked_users;
    if (result.tracking_reliability) {
      $("track-summary-detail").textContent = `${result.tracking_reliability.reliable_users} reliable tracks`;
    }
    $("total-candidates").textContent = result.candidate_windows;
    $("total-events").textContent = result.events.length;
    $("candidate-threshold").style.left = percent(result.candidate_threshold);
    $("verification-threshold").style.left = percent(result.confirmation_threshold);
    $("candidate-threshold").style.display = $("verification-threshold").style.display = "block";
    $("candidate-caption").textContent = `Detection threshold ${percent(result.candidate_threshold)}`;
    $("verification-caption").textContent = `Follow-up evidence threshold ${percent(result.confirmation_threshold)}`;
    $("chart-empty").hidden = true;
    renderEvents();
    renderContacts();
    drawMarkers();
    updatePlayhead();
    drawChart();
    message(`Analysis complete · ${result.events.length} verified event${result.events.length === 1 ? "" : "s"} · Play or seek to review.`, "complete");
  } catch (error) {
    message(error.message || "Video analysis failed. Try another recording.", "error");
  } finally {
    clearInterval(interval);
    setBusy(false);
  }
}

function renderEvents() {
  const list = $("event-list");
  list.replaceChildren();
  $("event-count").textContent = result.events.length;
  if (!result.events.length) {
    list.append(emptyParagraph("No verified events in this recording."));
    return;
  }
  result.events.forEach((event, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "event-row";
    const top = document.createElement("span");
    top.className = "event-row-top";
    const title = document.createElement("strong");
    title.textContent = `Event ${index + 1} · Verified`;
    const timestamp = document.createElement("time");
    timestamp.textContent = timeLabel(event.contact_time, true);
    top.append(title, timestamp);
    const bottom = document.createElement("span");
    bottom.className = "event-row-bottom";
    const confidence = document.createElement("span");
    confidence.textContent = `Score ${percent(event.confidence)}`;
    const verified = document.createElement("span");
    verified.textContent = `Confirmed ${timeLabel(event.verification_time, true)}`;
    bottom.append(confidence, verified);
    button.append(top, bottom);
    if (event.image_score != null) {
      const visual = document.createElement("span");
      visual.className = "event-image-score";
      visual.textContent = `Image evidence ${percent(event.image_score)}`;
      button.append(visual);
    }
    if (event.source) {
      const source = document.createElement("span");
      source.className = "event-image-score";
      source.textContent = event.source;
      button.append(source);
    }
    const contact = (result.contact_evidence || []).find(item => Math.abs(item.contact_time - event.contact_time) <= 1);
    if (contact) {
      const involved = document.createElement("span");
      involved.className = "event-image-score";
      involved.textContent = `Contact tracks ${contact.track_ids.map(id => `#${id}`).join(" & ")}`;
      button.append(involved);
    }
    button.addEventListener("click", () => {
      video.pause();
      video.currentTime = event.contact_time;
      updatePlayhead();
    });
    list.append(button);
  });
}

function renderContacts() {
  const list = $("contact-list"), contacts = result.contact_evidence || [];
  list.replaceChildren();
  $("contact-panel").hidden = !contacts.length;
  for (const contact of contacts) {
    const button = document.createElement("button"), label = document.createElement("span"), time = document.createElement("time");
    button.type = "button";
    button.className = "contact-row";
    label.textContent = `Tracks ${contact.track_ids.map(id => `#${id}`).join(" & ")}`;
    time.textContent = timeLabel(contact.contact_time, true);
    button.append(label, time);
    button.addEventListener("click", () => { video.pause(); video.currentTime = contact.contact_time; updatePlayhead(); });
    list.append(button);
  }
}

function drawMarkers() {
  const markerArea = $("markers");
  markerArea.replaceChildren();
  if (!result || !Number.isFinite(video.duration) || video.duration <= 0) return;
  const fragment = document.createDocumentFragment();
  const add = (time, checked) => {
    const marker = document.createElement("i");
    marker.className = checked ? "confirmed" : "";
    marker.style.left = `${Math.min(100, time / video.duration * 100)}%`;
    fragment.append(marker);
  };
  result.candidate.filter(point => point.score >= result.candidate_threshold).forEach(point => add(point.time, false));
  (result.contact_evidence || []).forEach(contact => add(contact.contact_time, false));
  result.events.forEach(event => add(event.verification_time, true));
  markerArea.append(fragment);
}

function summarizeTrackEvidence(frames) {
  const evidence = new Map();
  for (const frame of frames) {
    for (const track of frame.tracks) {
      const entry = evidence.get(track.id) || {count: 0, confidence: 0};
      entry.count++;
      entry.confidence += track.confidence;
      evidence.set(track.id, entry);
    }
  }
  return evidence;
}

function selectVisibleTracks(tracks, limit, priorityIds, retainedIds = new Set(), evidence = trackEvidence) {
  if (limit === "all") return tracks;
  const vehicleLabels = new Set(["car", "van", "truck", "bus", "motorcycle", "motorbike", "vehicle"]);
  const area = track => Math.max(0, track.box[2] - track.box[0]) * Math.max(0, track.box[3] - track.box[1]);
  const average = track => {
    const entry = evidence.get(track.id);
    return entry ? entry.confidence / entry.count : track.confidence;
  };
  const established = track => (evidence.get(track.id)?.count || 0) >= 4 && average(track) >= 0.35;
  const vehicle = track => vehicleLabels.has(track.detector_label || track.label);
  const usableSize = track => track.box[2] - track.box[0] >= 0.008 && track.box[3] - track.box[1] >= 0.012;
  const rank = track => Math.sqrt(area(track)) * (0.5 * track.confidence + 0.5 * average(track)) *
    (retainedIds.has(track.id) ? 1.35 : 1);
  const selected = tracks.filter(track => priorityIds.has(track.id) || (
    track.reliable !== false &&
    vehicle(track) &&
    (track.confidence >= 0.35 || (established(track) && track.confidence >= 0.15)) &&
    usableSize(track) &&
    area(track) >= (established(track) ? 0.00015 : 0.0008)
  )).sort((a, b) => Number(priorityIds.has(b.id)) - Number(priorityIds.has(a.id)) ||
    rank(b) - rank(a) || a.id - b.id
  ).slice(0, Number(limit));
  if (selected.length) return selected;
  // A quiet scene can contain only distant, lower-confidence but persistent vehicles.
  return tracks.filter(track => vehicle(track) && usableSize(track) && area(track) >= 0.00015 &&
    (evidence.get(track.id)?.count || 0) >= 8 && average(track) >= 0.30 && track.confidence >= 0.10
  ).sort((a, b) => rank(b) - rank(a) || a.id - b.id).slice(0, Math.min(2, Number(limit)));
}

function updateTracks(sample, tracks) {
  const signature = tracks.map(track => track.id).join(",");
  if (sample === lastTracks?.sample && signature === lastTracks?.signature) return;
  lastTracks = {sample, signature, ids: new Set(tracks.map(track => track.id))};
  const list = $("tracks-list");
  list.replaceChildren();
  const total = sample?.tracks.length || 0;
  $("visible-count").textContent = total > tracks.length ? `${tracks.length} / ${total}` : tracks.length;
  if (!tracks.length) {
    list.append(emptyParagraph(total ? "No vehicles meet the display filter." : result ? "No tracked road users at this time." : "Track details appear during playback."));
    return;
  }
  for (const track of tracks) {
    const row = document.createElement("div");
    row.className = "track-row";
    const label = document.createElement("span"), dot = document.createElement("i"), id = document.createElement("strong");
    dot.className = "dot track-dot";
    dot.style.background = trackColor(track.id);
    id.className = "track-id";
    id.textContent = `#${track.id}`;
    label.append(dot, id, document.createTextNode(track.label));
    const score = document.createElement("span");
    score.className = "track-certainty";
    score.textContent = track.type_confidence == null ? percent(track.confidence) : `Type ${percent(track.type_confidence)}`;
    if (track.type_confidence != null) {
      const detector = document.createElement("small");
      detector.textContent = `Detection ${percent(track.confidence)}`;
      score.append(detector);
    }
    row.append(label, score);
    list.append(row);
  }
}

function trackColor(id) {
  const colors = ["#61e3c3", "#f1c46b", "#8ec5ff", "#efa3e6", "#b4ec8a", "#f6a58b", "#bcafff"];
  return colors[id % colors.length];
}

function surface(canvas) {
  const width = canvas.clientWidth, height = canvas.clientHeight, ratio = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return {ctx, width, height};
}

function labelPosition(rect, labelWidth, bounds, placed) {
  const [x, y, w, h] = rect, [left, top, right, bottom] = bounds;
  const labelHeight = 17;
  const options = [[x, y - labelHeight - 2], [x, y + h + 2], [x + w + 2, y], [x - labelWidth - 2, y],
                   [x, y - 2 * labelHeight - 4], [x, y + h + labelHeight + 4]];
  let chosen, smallestOverlap = Infinity;
  for (const [px, py] of options) {
    const candidate = [Math.max(left, Math.min(px, right - labelWidth)), Math.max(top, Math.min(py, bottom - labelHeight))];
    const overlap = placed.reduce((sum, p) => sum + Math.max(0, Math.min(candidate[0] + labelWidth, p[0] + p[2]) - Math.max(candidate[0], p[0])) *
      Math.max(0, Math.min(candidate[1] + labelHeight, p[1] + p[3]) - Math.max(candidate[1], p[1])), 0);
    if (overlap < smallestOverlap) { smallestOverlap = overlap; chosen = candidate; }
    if (overlap === 0) break;
  }
  placed.push([...chosen, labelWidth, labelHeight]);
  return chosen;
}

function drawOverlay(frameIndex, seconds, visibleTracks) {
  const {ctx, width, height} = surface(overlay);
  const frames = result?.frames || [];
  const sample = frames[frameIndex];
  if (!sample || !video.videoWidth || !$("boxes").checked) return;
  const scale = Math.min(width / video.videoWidth, height / video.videoHeight);
  const w = video.videoWidth * scale, h = video.videoHeight * scale;
  const left = (width - w) / 2, top = (height - h) / 2;
  ctx.lineWidth = 1.6;
  ctx.font = "11px Segoe UI, sans-serif";
  const next = frames[frameIndex + 1];
  const interval = next ? next.time - sample.time : 0;
  const fraction = interval > 0 && interval <= 0.25 ? Math.max(0, Math.min(1, (seconds - sample.time) / interval)) : 0;
  const center = box => [left + (box[0] + box[2]) * w / 2, top + box[3] * h];
  const labels = [], placed = [];
  for (const track of visibleTracks) {
    const match = fraction > 0 ? next.tracks.find(item => item.id === track.id) : null;
    const box = match ? track.box.map((value, i) => value + (match.box[i] - value) * fraction) : track.box;
    const [x1, y1, x2, y2] = box;
    const x = left + x1 * w, y = top + y1 * h;
    const color = trackColor(track.id);
    ctx.strokeStyle = color;
    if ($("trails").checked) {
      ctx.beginPath();
      ctx.moveTo(...center(box));
      let laterTime = sample.time;
      for (let i = frameIndex; i >= 0 && sample.time - frames[i].time <= 1.5; i--) {
        const previous = frames[i].tracks.find(item => item.id === track.id);
        if (!previous || laterTime - frames[i].time > 0.25) break;
        ctx.lineTo(...center(previous.box));
        laterTime = frames[i].time;
      }
      ctx.globalAlpha = 0.8;
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
    const rect = [x, y, (x2 - x1) * w, (y2 - y1) * h];
    ctx.strokeRect(...rect);
    const label = `#${track.id} ${track.label} ${percent(track.type_confidence ?? track.confidence)}`;
    labels.push({label, rect, color});
  }
  for (const {label, rect, color} of labels) {
    const labelWidth = ctx.measureText(label).width + 8;
    const [labelX, labelY] = labelPosition(rect, labelWidth, [left, top, left + w, top + h], placed);
    ctx.fillStyle = "#102536e8";
    ctx.fillRect(labelX, labelY, labelWidth, 17);
    ctx.fillStyle = color;
    ctx.fillText(label, labelX + 4, labelY + 12);
  }
  const contact = (result.contact_evidence || []).find(item => seconds + 0.0002 >= item.contact_time && seconds <= item.verification_time + 0.5);
  if (contact) {
    const [x1, y1, x2, y2] = contact.box;
    const confirmed = result.events.some(event => Math.abs(event.contact_time - contact.contact_time) <= 1 && seconds >= event.verification_time);
    ctx.save();
    ctx.strokeStyle = confirmed ? "#ff505d" : "#ffc56b";
    ctx.lineWidth = 2.5;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(left + x1 * w, top + y1 * h, (x2 - x1) * w, (y2 - y1) * h);
    ctx.restore();
  }
}

function drawChart() {
  const {ctx, width, height} = surface(timeline);
  if (!result || width < 80 || height < 60) return;
  const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : result.frames.at(-1)?.time || 1;
  const left = 33, right = width - 14, top = 9, bottom = height - 21;
  const x = seconds => left + Math.max(0, Math.min(1, seconds / duration)) * (right - left);
  const y = value => bottom - value * (bottom - top);
  ctx.font = "11px Segoe UI, sans-serif";
  ctx.fillStyle = "#647789";
  ctx.strokeStyle = "#e4eaef";
  ctx.lineWidth = 1;
  for (const value of [0, 0.5, 1]) {
    ctx.fillText(`${value * 100}%`, 0, y(value) + 4);
    ctx.beginPath(); ctx.moveTo(left, y(value)); ctx.lineTo(right, y(value)); ctx.stroke();
  }
  for (let tick = 0; tick <= 4; tick++) {
    const seconds = duration * tick / 4;
    const label = timeLabel(seconds);
    const textWidth = ctx.measureText(label).width;
    ctx.fillText(label, Math.max(left, Math.min(right - textWidth, x(seconds) - textWidth / 2)), height - 3);
  }
  ctx.setLineDash([4, 4]);
  for (const [threshold, color] of [[result.candidate_threshold, "#b87520"], [result.confirmation_threshold, "#087b78"]]) {
    ctx.strokeStyle = color + "88";
    ctx.beginPath(); ctx.moveTo(left, y(threshold)); ctx.lineTo(right, y(threshold)); ctx.stroke();
  }
  ctx.setLineDash([]);
  for (const [points, color] of [[result.candidate, "#b87520"], [result.confirmation, "#087b78"], [result.image_evidence || [], "#7656bf"]]) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    points.forEach((point, index) => {
      if (index === 0) ctx.moveTo(x(point.time), y(point.score));
      else ctx.lineTo(x(point.time), y(point.score));
    });
    ctx.stroke();
  }
  for (const event of result.events) {
    ctx.strokeStyle = "#bd435188";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x(event.verification_time), top); ctx.lineTo(x(event.verification_time), bottom); ctx.stroke();
  }
  ctx.strokeStyle = "#142639";
  ctx.beginPath(); ctx.moveTo(x(video.currentTime), top); ctx.lineTo(x(video.currentTime), bottom); ctx.stroke();
}

function updatePlayhead() {
  const seconds = video.currentTime || 0;
  const frameSeconds = presentedTime ?? seconds;
  const duration = Number.isFinite(video.duration) ? video.duration : 0;
  seek.value = seconds;
  $("timecode").textContent = `${timeLabel(seconds)} / ${timeLabel(duration)}`;
  $("playhead-time").textContent = timeLabel(seconds, true);
  let frameIndex = result && !video.seeking ? latestIndex(result.frames, frameSeconds + 0.0002) : -1;
  const sample = result?.frames[frameIndex];
  if (sample && frameSeconds - sample.time > 0.25) frameIndex = -1;
  const displayedSample = frameIndex >= 0 ? sample : null;
  const incidents = [...(result?.events || []), ...(result?.contact_evidence || [])].filter(event => event.track_ids?.length);
  const activeIncident = incidents.filter(event => frameSeconds >= event.contact_time - 1.5 && frameSeconds <= event.verification_time + 1)
    .sort((a, b) => Math.abs(frameSeconds - a.contact_time) - Math.abs(frameSeconds - b.contact_time))[0];
  const priorityIds = new Set(activeIncident ? activeIncident.track_ids : incidents.flatMap(event => event.track_ids));
  const retainedIds = displayedSample && lastTracks?.sample &&
    Math.abs(displayedSample.time - lastTracks.sample.time) <= 0.25 ? lastTracks.ids : new Set();
  const visibleTracks = selectVisibleTracks(displayedSample?.tracks || [], $("track-limit").value, priorityIds, retainedIds);
  drawOverlay(frameIndex, frameSeconds, visibleTracks);
  updateTracks(displayedSample, visibleTracks);
  const candidate = result ? latest(result.candidate, seconds)?.score : null;
  const confirmation = result ? latest(result.confirmation, seconds)?.score : null;
  const visual = result ? latest(result.image_evidence || [], seconds)?.score : null;
  $("candidate-value").textContent = percent(candidate);
  $("verification-value").textContent = percent(confirmation);
  $("image-value").textContent = percent(visual);
  $("candidate-fill").style.width = percent(candidate ?? 0);
  $("verification-fill").style.width = percent(confirmation ?? 0);
  $("image-fill").style.width = percent(visual ?? 0);

  let state = "", label = result ? "Monitoring · No confirmed event" : "Awaiting analysis";
  const event = result?.events.find(item => seconds >= item.verification_time && seconds < item.verification_time + 2);
  if (event) {
    state = "verified";
    label = `Verified event · ${timeLabel(event.verification_time, true)}`;
  } else if (result && (result.contact_evidence || []).some(item => seconds >= item.contact_time && seconds <= item.verification_time + 0.5)) {
    state = "candidate";
    label = "Close-contact motion evidence";
  } else if (result && candidate >= result.candidate_threshold) {
    state = "candidate";
    label = "Candidate · Checking evidence";
  } else if (result && candidate == null) {
    label = "Collecting initial observations";
  }
  $("decision").className = `decision ${state}`;
  $("decision-text").textContent = label;
  $("stage-state").hidden = !state;
  $("stage-state").className = `stage-state ${state}`;
  $("stage-state").textContent = label;
}

function tick() {
  updatePlayhead();
  if (!video.paused && !video.ended) animation = requestAnimationFrame(tick);
}

async function playPause() {
  if (video.paused) {
    if (video.ended) video.currentTime = 0;
    try { await video.play(); } catch { message("Playback could not start. Choose a browser-playable video.", "error"); }
  } else video.pause();
}

video.addEventListener("loadedmetadata", () => {
  seek.max = video.duration;
  seek.disabled = false;
  $("play").disabled = false;
  $("fullscreen").disabled = false;
  $("recording-detail").textContent = `${video.videoWidth} × ${video.videoHeight} · ${timeLabel(video.duration)}`;
  updatePlayhead();
  drawMarkers();
  drawChart();
});
if (typeof video.requestVideoFrameCallback === "function") {
  const onVideoFrame = (_, metadata) => {
    presentedTime = metadata.mediaTime;
    updatePlayhead();
    video.requestVideoFrameCallback(onVideoFrame);
  };
  video.requestVideoFrameCallback(onVideoFrame);
}
video.addEventListener("seeking", () => { presentedTime = null; updatePlayhead(); });
video.addEventListener("error", () => {
  if (source) message("Your browser could not play this recording. Try an MP4 with H.264 video.", "error");
});
video.addEventListener("play", () => {
  $("play").classList.add("playing");
  $("play").setAttribute("aria-label", "Pause video");
  cancelAnimationFrame(animation);
  tick();
});
for (const event of ["pause", "ended"]) video.addEventListener(event, () => {
  cancelAnimationFrame(animation);
  $("play").classList.remove("playing");
  $("play").setAttribute("aria-label", "Play video");
  updatePlayhead();
});
for (const event of ["timeupdate", "seeked"]) video.addEventListener(event, () => {
  updatePlayhead();
  drawChart();
});
$("play").addEventListener("click", playPause);
seek.addEventListener("input", () => { video.currentTime = Number(seek.value); });
$("rate").addEventListener("change", event => { video.playbackRate = Number(event.target.value); });
$("boxes").addEventListener("change", updatePlayhead);
$("trails").addEventListener("change", updatePlayhead);
$("track-limit").addEventListener("change", () => { lastTracks = undefined; updatePlayhead(); });
$("fullscreen").addEventListener("click", () => { $("stage").requestFullscreen?.().catch(() => {}); });
$("open-file").addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  if (!fileInput.files.length) return;
  const file = fileInput.files[0];
  fileInput.value = "";
  if (file.size > 200 * 1024 * 1024) { message("Choose a video smaller than 200 MB.", "error"); return; }
  sampleSelect.value = "";
  selectSource({file, name: file.name});
});
sampleSelect.addEventListener("change", () => {
  const sample = samples.find(item => item.id === sampleSelect.value);
  selectSource(sample ? {id: sample.id, name: sample.name, url: sample.video_url} : null);
});
$("analyze").addEventListener("click", analyze);
$("model-profile").addEventListener("change", () => {
  clearResult();
  if (source) message("Select Analyze recording to evaluate the chosen models.");
});
const observer = new ResizeObserver(() => { updatePlayhead(); drawChart(); });
observer.observe($("stage"));
observer.observe($("chart-container"));

async function initialize() {
  const requestedModel = new URLSearchParams(location.search).get("model");
  try {
    const response = await fetch("/api/review/models");
    if (response.ok) {
      const status = await response.json();
      const select = $("model-profile");
      if (status.fusion_ready) {
        const option = select.querySelector('[value="focused-fusion"]');
        option.disabled = false;
        option.hidden = false;
      }
      if (status.latest_ready === false) {
        select.querySelector('[value="latest"]').disabled = true;
        if (select.value === "latest") select.value = "focused";
      }
    }
  } catch { /* The established models are still available. */ }
  const modelOption = Array.from($("model-profile").options).find(option => option.value === requestedModel && !option.disabled);
  if (modelOption) $("model-profile").value = requestedModel;
  try {
    const response = await fetch("/api/review/samples");
    if (!response.ok) throw new Error("Examples unavailable");
    samples = await response.json();
    samples.forEach(sample => sampleSelect.add(new Option(sample.name, sample.id)));
    if (samples.length && !source) {
      const requested = new URLSearchParams(location.search).get("sample");
      const first = samples.find(sample => sample.id === requested) || samples[0];
      sampleSelect.value = first.id;
      selectSource({id: first.id, name: first.name, url: first.video_url});
      await analyze();
    }
  } catch {
    message("Example recordings unavailable. Open your own video to begin.");
  }
  if (!busy) setBusy(false);
}

initialize();
