"use strict";
// Every piece of text from the server or the model is put on the page with
// textContent or createTextNode, never as HTML.

const $ = (id) => document.getElementById(id);
const POLL_MS = 1000;
let polling = null;
let uploading = false;

async function api(path, options) {
  const response = await fetch(path, options);
  let body = null;
  try { body = await response.json(); } catch (e) { /* no JSON body */ }
  if (!response.ok) {
    const detail = body && body.detail;
    throw new Error(typeof detail === "string" ? detail : "The request failed (" + response.status + ").");
  }
  return body;
}

function show(id, text, kind) {
  const element = $(id);
  element.textContent = text;
  element.className = kind || "";
}

function formatTime(seconds) {
  const total = Math.floor(seconds);
  const m = Math.floor(total / 60);
  const s = total % 60;
  return m + ":" + String(s).padStart(2, "0");
}

function renderStatus(status) {
  const list = $("video-list");
  list.replaceChildren();
  for (const video of status.videos) {
    const item = document.createElement("li");
    item.textContent = video.name + " (" + (video.size / 1048576).toFixed(1) + " MB)";
    list.appendChild(item);
  }
  const job = status.job;
  const running = job.state === "running";
  $("process-button").disabled = running || uploading || status.videos.length === 0;
  $("upload-button").disabled = running || uploading;
  $("job-progress").hidden = !running;
  if (running) {
    const part = job.total ? job.done / job.total : 0;
    $("job-progress").value = (Math.max(job.stage_number, 1) - 1 + part) / job.stage_count;
    show("job-message", job.stage + " (step " + job.stage_number + " of " + job.stage_count + ")"
      + (job.total ? ": " + job.done + "/" + job.total : "") + "...");
  } else if (job.state === "failed") {
    show("job-message", job.message, "error");
  } else if (job.state === "done") {
    show("job-message", "Processing finished." + (job.warnings.length ? " " + job.warnings.join(" ") : ""),
      job.warnings.length ? "warning" : "");
  } else {
    show("job-message", "");
  }
  if (status.index_problem) {
    show("index-message", "The saved index was not loaded: " + status.index_problem, "error");
  } else {
    show("index-message", status.chunks ? status.chunks + " passages are ready to search."
      : "Nothing is indexed yet: upload videos, then process them.");
  }
  $("ask-button").disabled = status.chunks === 0;
  return running;
}

async function refresh() {
  try {
    const running = renderStatus(await api("/api/status"));
    if (running && polling === null) {
      polling = setInterval(refresh, POLL_MS);
    } else if (!running && polling !== null) {
      clearInterval(polling);
      polling = null;
    }
  } catch (e) {
    show("job-message", e.message, "error");
  }
}

function sendFile(file) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", "/api/videos?name=" + encodeURIComponent(file.name));
    request.upload.onprogress = (event) => {
      if (event.lengthComputable) { $("upload-progress").value = (100 * event.loaded) / event.total; }
    };
    request.onload = () => {
      if (request.status === 201) { resolve(); return; }
      let detail = "The upload failed (" + request.status + ").";
      try { detail = JSON.parse(request.responseText).detail || detail; } catch (e) { /* keep the default */ }
      reject(new Error(typeof detail === "string" ? detail : "The file was refused."));
    };
    request.onerror = () => reject(new Error("The upload could not reach the server."));
    request.send(file);
  });
}

async function upload() {
  const file = $("file").files[0];
  if (!file) { show("upload-message", "Choose a video file first.", "error"); return; }
  uploading = true;
  $("upload-button").disabled = true;
  $("upload-progress").value = 0;
  $("upload-progress").hidden = false;
  show("upload-message", "Uploading " + file.name + "...");
  try {
    await sendFile(file);
    show("upload-message", "Uploaded " + file.name + ".");
    $("file").value = "";
  } catch (e) {
    show("upload-message", e.message, "error");
  }
  uploading = false;
  $("upload-progress").hidden = true;
  await refresh();
}

async function process() {
  try {
    await api("/api/process", { method: "POST" });
  } catch (e) {
    show("job-message", e.message, "error");
    return;
  }
  await refresh();
}

function play(number, seconds) {
  const video = $("video");
  const url = "/api/videos/" + encodeURIComponent(number);
  $("player").hidden = false;
  $("now-playing").textContent = "Video " + number + " from " + formatTime(seconds);
  const start = () => { video.currentTime = seconds; video.play().catch(() => { /* the user can press play */ }); };
  if (video.getAttribute("src") === url && video.readyState >= 1) {
    start();
  } else {
    video.addEventListener("loadedmetadata", start, { once: true });
    video.setAttribute("src", url);
  }
  video.scrollIntoView({ behavior: "smooth", block: "center" });
}

function timeButton(label, number, seconds) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "time";
  button.textContent = label;
  button.addEventListener("click", () => play(number, seconds));
  return button;
}

// "Video 3 ... 12:05" in the model's text becomes a button when that video can be played.
const MENTION = /Video\s+(\d+)([^\n]{0,80}?)(\d{1,3}):([0-5]\d)/g;

function renderAnswer(text, playable) {
  const target = $("answer-text");
  target.replaceChildren();
  let last = 0;
  for (const match of text.matchAll(MENTION)) {
    const number = match[1];
    if (!playable.has(number)) { continue; }
    target.appendChild(document.createTextNode(text.slice(last, match.index)));
    target.appendChild(timeButton(match[0], number, Number(match[3]) * 60 + Number(match[4])));
    last = match.index + match[0].length;
  }
  target.appendChild(document.createTextNode(text.slice(last)));
}

function renderSources(sources) {
  const target = $("sources");
  target.replaceChildren(document.createTextNode("Sources: "));
  for (const source of sources) {
    const label = "Video " + source.number + (source.title ? " (" + source.title + ")" : "")
      + " " + formatTime(source.start) + "-" + formatTime(source.end);
    if (source.video_url) {
      const holder = document.createElement("span");
      holder.className = "source";
      holder.appendChild(timeButton(label, source.number, source.start));
      target.appendChild(holder);
    } else {
      const holder = document.createElement("span");
      holder.className = "source";
      holder.textContent = label;
      target.appendChild(holder);
    }
  }
}

async function ask(event) {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question) { return; }
  $("ask-button").disabled = true;
  show("ask-message", "Thinking...");
  $("answer").hidden = true;
  try {
    const reply = await api("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const playable = new Set(reply.sources.filter((s) => s.video_url).map((s) => s.number));
    renderAnswer(reply.answer, playable);
    renderSources(reply.sources);
    $("answer").hidden = false;
    show("ask-message", reply.low_relevance ? "These passages may not be a close match." : "", "warning");
  } catch (e) {
    show("ask-message", e.message, "error");
  }
  $("ask-button").disabled = false;
}

$("upload-button").addEventListener("click", upload);
$("process-button").addEventListener("click", process);
$("ask-form").addEventListener("submit", ask);
refresh();
