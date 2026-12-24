"use strict";
// Every piece of text from the server or the model is put on the page with
// textContent or createTextNode, never as HTML.

const $ = (id) => document.getElementById(id);
const POLL_MS = 1000;
let polling = null;
let uploading = false;
let csrf = "";        // the sign-in's security token; empty when accounts are off
let user = null;
let accounts = false;
let courseId = null;
let visit = 0;        // counts the times a course was put on show

// Asked before a request: tells afterwards whether the page still shows the same course.
// If not, the answer is about a course no longer on show, and is dropped.
function sameVisit() {
  const asked = visit;
  return () => asked === visit;
}

// What the page offers follows the role; the server checks every request itself.
const isAdministrator = () => user.role === "administrator";
const isStaff = () => isAdministrator() || user.role === "teacher";

// The lecture routes of the course on show.
const base = () => "/api/courses/" + courseId;

async function api(path, options) {
  const headers = Object.assign({}, options && options.headers);
  if (csrf) { headers["X-CSRF-Token"] = csrf; }
  const response = await fetch(path, Object.assign({}, options, { headers }));
  let body = null;
  try { body = await response.json(); } catch (e) { /* no JSON body */ }
  if (!response.ok) {
    const detail = body && body.detail;
    const error = new Error(typeof detail === "string" ? detail : "The request failed (" + response.status + ").");
    error.status = response.status;
    throw error;
  }
  return body;
}

// A session that ended (or never began) goes back to the sign-in form.
function signedOut() {
  clearInterval(polling);
  polling = null;
  clearPasswords();
  $("app").hidden = true;
  $("password-section").hidden = true;
  $("login-section").hidden = false;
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
  const queued = job.state === "queued";
  const running = job.state === "running" || queued;
  $("process-button").disabled = running || uploading || status.videos.length === 0;
  $("upload-button").disabled = running || uploading;
  $("job-progress").hidden = job.state !== "running";
  if (queued) {
    show("job-message", (job.resumed ? "Resumed after a restart. " : "")
      + (job.ahead > 0 ? "Waiting for " + job.ahead + " other course" + (job.ahead === 1 ? "" : "s")
        + " to finish processing..." : "Starting..."));
  } else if (running) {
    const part = job.total ? job.done / job.total : 0;
    $("job-progress").value = (Math.max(job.stage_number, 1) - 1 + part) / job.stage_count;
    show("job-message", (job.resumed ? "Resumed after a restart. " : "")
      + job.stage + " (step " + job.stage_number + " of " + job.stage_count + ")"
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
  const current = sameVisit();
  try {
    const status = await api(base() + "/status");
    if (!current()) { return; }
    const running = renderStatus(status);
    if (running && polling === null) {
      polling = setInterval(refresh, POLL_MS);
    } else if (!running && polling !== null) {
      clearInterval(polling);
      polling = null;
    }
  } catch (e) {
    if (e.status === 401) { signedOut(); return; }
    if (current()) { show("job-message", e.message, "error"); }
  }
}

function sendFile(file) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", base() + "/videos?name=" + encodeURIComponent(file.name));
    if (csrf) { request.setRequestHeader("X-CSRF-Token", csrf); }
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
  const current = sameVisit();
  uploading = true;
  $("upload-button").disabled = true;
  $("upload-progress").value = 0;
  $("upload-progress").hidden = false;
  show("upload-message", "Uploading " + file.name + "...");
  try {
    await sendFile(file);
    if (current()) { show("upload-message", "Uploaded " + file.name + "."); }
    $("file").value = "";
  } catch (e) {
    if (current()) { show("upload-message", e.message, "error"); }
  }
  uploading = false;
  $("upload-progress").hidden = true;
  await refresh();
}

async function process() {
  const current = sameVisit();
  try {
    await api(base() + "/process", { method: "POST" });
  } catch (e) {
    if (current()) { show("job-message", e.message, "error"); }
    return;
  }
  await refresh();
}

function play(number, seconds) {
  const video = $("video");
  const url = base() + "/videos/" + encodeURIComponent(number);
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
  const current = sameVisit();
  $("ask-button").disabled = true;
  show("ask-message", "Thinking...");
  $("answer").hidden = true;
  try {
    const reply = await api(base() + "/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    if (!current()) { return; }
    const playable = new Set(reply.sources.filter((s) => s.video_url).map((s) => s.number));
    renderAnswer(reply.answer, playable);
    renderSources(reply.sources);
    $("answer").hidden = false;
    show("ask-message", reply.low_relevance ? "These passages may not be a close match." : "", "warning");
  } catch (e) {
    if (!current()) { return; }
    show("ask-message", e.message, "error");
  }
  $("ask-button").disabled = false;
}

async function login(event) {
  event.preventDefault();
  try {
    await api("/api/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username: $("login-user").value, password: $("login-password").value }),
    });
    location.reload();
  } catch (e) {
    show("login-message", e.message, "error");
  }
}

async function choosePassword(event) {
  event.preventDefault();
  if ($("password-new").value !== $("password-again").value) {
    show("password-message", "The two new passwords are not the same.", "error");
    return;
  }
  try {
    await send("POST", "/api/me/password", { current: $("password-current").value, new: $("password-new").value });
    location.reload();
  } catch (e) {
    show("password-message", e.message, "error");
  }
}

async function logout() {
  try { await api("/api/logout", { method: "POST" }); } catch (e) { /* signed out already */ }
  location.reload();
}

function option(value, label) {
  const element = document.createElement("option");
  element.value = value;
  element.textContent = label;
  return element;
}

// The spoken languages the course picker offers; any other code can be set through the API.
const LANGUAGES = [
  ["", "Server default"], ["auto", "Detect from each video"], ["en", "English"], ["hi", "Hindi"],
  ["mr", "Marathi"], ["gu", "Gujarati"], ["bn", "Bengali"], ["ta", "Tamil"], ["te", "Telugu"],
  ["de", "German"], ["fr", "French"], ["es", "Spanish"],
];
let courseLanguages = {};

async function loadCourses(select) {
  const courses = await api("/api/courses");
  courseLanguages = Object.fromEntries(courses.map((course) => [course.id, course.language || ""]));
  const picker = $("course");
  picker.replaceChildren(...courses.map((course) => option(course.id, course.title)));
  const none = courses.length === 0;
  $("lectures").hidden = none;
  $("ask").hidden = none;
  $("language-label").hidden = none || !isStaff();
  $("launch-button").hidden = none || !isStaff();
  show("course-message", !none ? "" : isStaff() ? "No course is assigned to you yet: ask an administrator."
    : "You are not enrolled in any course yet.");
  if (none) { courseId = null; return; }
  const wanted = select || Number(new URLSearchParams(location.search).get("course"));
  picker.value = String(courses.some((course) => course.id === wanted) ? wanted : courses[0].id);
  await chooseCourse();
}

async function chooseCourse() {
  courseId = $("course").value;
  visit += 1;
  const known = LANGUAGES.some(([code]) => code === courseLanguages[courseId]);
  const choices = known ? LANGUAGES : [...LANGUAGES, [courseLanguages[courseId], courseLanguages[courseId]]];
  $("language").replaceChildren(...choices.map(([code, name]) => option(code, name)));
  $("language").value = courseLanguages[courseId] || "";
  clearInterval(polling);
  polling = null;
  $("answer").hidden = true;
  $("player").hidden = true;
  $("video").removeAttribute("src");
  for (const id of ["course-message", "ask-message", "upload-message", "people-message", "staff-message"]) { show(id, ""); }
  await Promise.all([refresh(), loadPeople()]);
}

async function setLanguage() {
  const current = sameVisit(), id = courseId;
  try {
    const language = $("language").value;
    await api(base() + "/language", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ language: language || null }),
    });
    courseLanguages[id] = language;
    if (!current()) { return; }
    show("course-message", "Videos processed from now on are transcribed in this language; "
      + "ones already transcribed keep their transcript.");
  } catch (e) {
    if (current()) { show("course-message", e.message, "error"); }
  }
}

async function showLaunchLink() {
  const current = sameVisit();
  try {
    const link = await api(base() + "/launch-link?days=30");
    if (!current()) { return; }
    show("course-message", "Paste this into Moodle as a URL resource (works for 30 days): " + link.url);
  } catch (e) {
    if (!current()) { return; }
    show("course-message", e.message === "Not Found"
      ? "Moodle links are off: see docs/MOODLE.md." : e.message, "error");
  }
}

async function createCourse(event) {
  event.preventDefault();
  try {
    const course = await api("/api/courses", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: $("course-title").value }),
    });
    $("course-title").value = "";
    await loadCourses(course.id);
  } catch (e) {
    show("course-message", e.message, "error");
  }
}

const ROLES = ["student", "teacher", "administrator"];

function send(method, path, body) {
  return api(path, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
}

// One line per person, each with a Remove button that calls `remove(person)`.
function peopleList(people, remove) {
  return people.map((person) => {
    const item = document.createElement("li");
    item.textContent = person.username + " ";
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = "Remove";
    button.addEventListener("click", () => remove(person));
    item.appendChild(button);
    return item;
  });
}

// The account that everyone with a course's Moodle links shares; it can be in that course only.
const SHARED = "moodle-course-";
const isShared = (person) => person.username.toLowerCase().startsWith(SHARED);
const LINKS_END = " The Moodle links made so far for their courses stop working: make new ones for Moodle.";

// Offers the people who have `role`, are not in the course already and may be.
function offerOthers(everyone, role, inCourse, picker, button) {
  const here = new Set(inCourse.map((person) => person.id));
  const others = everyone.filter((person) => person.role === role && !here.has(person.id)
    && (!isShared(person) || person.username.toLowerCase() === SHARED + courseId));
  $(picker).replaceChildren(...others.map((person) => option(person.id, person.username)));
  $(button).disabled = others.length === 0;
}

function accountLine(person) {
  const item = document.createElement("li");
  const label = document.createElement("label");
  label.textContent = person.username + " ";
  const role = document.createElement("select");
  role.replaceChildren(...ROLES.map((name) => option(name, name)));
  role.value = person.role;
  role.disabled = person.id === user.id || isShared(person);
  role.addEventListener("change", () => {
    if (!confirm("Change the role of " + person.username + " to " + role.value + "? This takes them out of their courses."
      + (person.role === "teacher" ? LINKS_END : ""))) {
      role.value = person.role;
      return;
    }
    changeStaff(() => send("PUT", "/api/users/" + encodeURIComponent(person.id) + "/role", { role: role.value }),
      person.username + " is now: " + role.value + ".");
  });
  label.appendChild(role);
  item.appendChild(label);
  return item;
}

async function loadPeople() {
  $("people").hidden = !(accounts && isStaff());
  $("staff").hidden = !(accounts && isAdministrator());
  $("enroll-form").hidden = isAdministrator();    // an administrator picks from every student
  if ($("people").hidden) { return; }
  const current = sameVisit();
  try {
    const [enrolled, everyone, teachers] = await Promise.all([
      api(base() + "/students"), api("/api/users"), isAdministrator() ? api(base() + "/teachers") : []]);
    if (!current()) { return; }
    $("student-list").replaceChildren(...peopleList(enrolled, (person) => changeEnrollment("DELETE", person.id)));
    offerOthers(everyone, "student", enrolled, "student-pick", "enroll-button");
    if (!isAdministrator()) { return; }
    $("teacher-list").replaceChildren(...peopleList(teachers, (person) => {
      if (confirm("Remove " + person.username + " from this course?" + LINKS_END)) { changeTeacher("DELETE", person.id); }
    }));
    offerOthers(everyone, "teacher", teachers, "teacher-pick", "assign-button");
    $("account-list").replaceChildren(...everyone.map(accountLine));
  } catch (e) {
    if (current()) { show("people-message", e.message, "error"); }
  }
}

async function changeEnrollment(method, studentId) {
  const current = sameVisit();
  try {
    await api(base() + "/students/" + encodeURIComponent(studentId), { method });
    if (current()) { show("people-message", ""); }
  } catch (e) {
    if (current()) { show("people-message", e.message, "error"); }
  }
  await loadPeople();
}

async function enrollByName(event) {
  event.preventDefault();
  const current = sameVisit();
  try {
    await send("POST", base() + "/students", { username: $("enroll-name").value });
    if (current()) {
      $("enroll-name").value = "";
      show("people-message", "");
    }
  } catch (e) {
    if (current()) { show("people-message", e.message, "error"); }
  }
  await loadPeople();
}

// Runs one change an administrator made, says how it went and shows the lists as they now are.
async function changeStaff(change, done) {
  const current = sameVisit();
  try {
    await change();
    if (current()) { show("staff-message", done); }
  } catch (e) {
    if (current()) { show("staff-message", e.message, "error"); }
  }
  await loadPeople();
}

function changeTeacher(method, teacherId) {
  return changeStaff(() => api(base() + "/teachers/" + encodeURIComponent(teacherId), { method }), "");
}

function createAccount(event) {
  event.preventDefault();
  const role = $("user-role").value;
  return changeStaff(async () => {
    await send("POST", "/api/users", { username: $("user-name").value, password: $("user-password").value, role });
    $("user-name").value = "";
    $("user-password").value = "";
  }, role === "administrator" ? "Administrator created."
    : "Account created: now add the " + role + " to their courses.");
}

// A class from a file. It is checked first, and what was checked is what is imported,
// even if the file is changed in between.
const CLASS_FILE_LIMIT = 1048576;   // the server's own limit
let classFile = null;
let classChecks = 0;                // counts the checks, so a late answer about another file is dropped

const count = (number, noun) => number + " " + noun + (number === 1 ? "" : "s");

function forgetClassFile() {
  classFile = null;
  classChecks += 1;
  $("class-import").disabled = true;
  $("class-problems").replaceChildren();
  show("class-message", "");
}

function sendClass(path, bytes) {
  return api(path, { method: "POST", headers: { "Content-Type": "text/csv" }, body: bytes });
}

function renderPlan(plan) {
  $("class-problems").replaceChildren(...plan.problems.map((found) => {
    const item = document.createElement("li");
    item.textContent = "Row " + found.row + ": " + found.problem;
    return item;
  }));
  const counts = count(plan.new_accounts, "new account") + ", "
    + count(plan.existing_accounts, "existing account") + " to enroll, "
    + count(plan.enrollments, "enrollment") + " in all"
    + (plan.unchanged_rows ? ", " + count(plan.unchanged_rows, "row") + " already in place" : "") + "."
    + (plan.ignored_columns.length ? " Columns not used: " + plan.ignored_columns.join(", ") + "." : "");
  if (plan.problems.length) {
    show("class-message", counts + " Nothing can be imported until these problems are corrected:", "error");
  } else {
    show("class-message", counts + (plan.enrollments ? " Nothing is changed yet." : " There is nothing to import."));
  }
}

async function checkClass() {
  forgetClassFile();
  const check = classChecks;
  const file = $("class-file").files[0];
  if (!file) { show("class-message", "Choose a CSV file first.", "error"); return; }
  if (file.size > CLASS_FILE_LIMIT) {
    show("class-message", "The file is larger than " + CLASS_FILE_LIMIT / 1024 + " KB.", "error");
    return;
  }
  show("class-message", "Checking " + file.name + "...");
  try {
    const bytes = await file.arrayBuffer();
    const plan = await sendClass("/api/users/import/preview", bytes);
    if (check !== classChecks) { return; }
    renderPlan(plan);
    if (!plan.problems.length && plan.enrollments) {
      classFile = bytes;
      $("class-import").disabled = false;
    }
  } catch (e) {
    if (check === classChecks) { show("class-message", e.message, "error"); }
  }
}

// The only time the passwords can be seen: saved at once, and the link stays in case the browser did not.
function clearPasswords() {
  const link = $("class-passwords");
  if (link.href) { URL.revokeObjectURL(link.href); }
  link.removeAttribute("href");
  link.hidden = true;
}

function offerPasswords(text) {
  const link = $("class-passwords");
  link.href = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
  link.hidden = false;
  link.click();
}

async function importClass() {
  const bytes = classFile;
  clearPasswords();
  const controls = ["class-file", "class-check", "class-import"].map($);
  forgetClassFile();
  controls.forEach((control) => { control.disabled = true; });
  show("class-message", "Importing... This can take a few minutes for a large class: keep this page open.");
  try {
    const done = await sendClass("/api/users/import", bytes);
    if (done.passwords_csv) { offerPasswords(done.passwords_csv); }
    show("class-message", "Imported: " + count(done.new_accounts, "new account") + ", "
      + count(done.enrollments, "enrollment") + "." + (done.passwords_csv
      ? " The first passwords are in first-passwords.csv. They cannot be shown again: hand them out, then delete the file."
      : ""));
  } catch (e) {
    // Without an answer from the server itself, nobody knows here whether it was done.
    show("class-message", e.status && e.status < 500 ? e.message
      : "The import was interrupted: check the file again to see whether the class was imported.", "error");
  }
  $("class-file").disabled = false;
  $("class-check").disabled = false;
  await loadPeople();
}

async function start() {
  try {
    const me = await api("/api/me");
    accounts = me.accounts;
    csrf = me.csrf_token;
    user = me.user;
    if (me.choose_password) { $("password-section").hidden = false; return; }
  } catch (e) {
    show("login-message", e.message, "error");
    $("login-section").hidden = false;
    return;
  }
  if (!user) { $("login-section").hidden = false; return; }
  $("app").hidden = false;
  $("who").textContent = accounts ? user.username + " (" + user.role + ")" : "";
  $("logout-button").hidden = !accounts;
  $("course-form").hidden = !isAdministrator();
  $("upload-tools").hidden = !isStaff();
  $("process-button").hidden = !isStaff();
  $("user-role").replaceChildren(...ROLES.map((name) => option(name, name)));
  try {
    await loadCourses();
  } catch (e) {
    if (e.status === 401) { signedOut(); } else { show("course-message", e.message, "error"); }
  }
}

$("login-form").addEventListener("submit", login);
$("logout-button").addEventListener("click", logout);
$("password-form").addEventListener("submit", choosePassword);
$("password-logout").addEventListener("click", logout);
$("course").addEventListener("change", chooseCourse);
$("course-form").addEventListener("submit", createCourse);
$("language").addEventListener("change", setLanguage);
$("launch-button").addEventListener("click", showLaunchLink);
$("enroll-button").addEventListener("click", () => {
  if ($("student-pick").value) { changeEnrollment("PUT", $("student-pick").value); }
});
$("enroll-form").addEventListener("submit", enrollByName);
$("assign-button").addEventListener("click", () => {
  if ($("teacher-pick").value) { changeTeacher("PUT", $("teacher-pick").value); }
});
$("user-form").addEventListener("submit", createAccount);
$("class-file").addEventListener("change", forgetClassFile);
$("class-check").addEventListener("click", checkClass);
$("class-import").addEventListener("click", importClass);
$("upload-button").addEventListener("click", upload);
$("process-button").addEventListener("click", process);
$("ask-form").addEventListener("submit", ask);
start();
