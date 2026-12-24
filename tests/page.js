"use strict";
// Runs web_static/app.js against a stand-in for the browser: elements that
// hold what the page puts in them, and a server whose answers each check gives
// when it wants them, so an answer can arrive after another course was picked.
// `node tests/page.js NAME` runs one check; tests/test_page.py runs them all.
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

class Element {
  constructor() {
    Object.assign(this, { children: [], listeners: {}, hidden: false, disabled: false, value: "", className: "", own: "" });
  }
  get textContent() { return this.own + this.children.map((child) => child.textContent).join(""); }
  set textContent(text) { this.own = text; this.children = []; }
  replaceChildren(...children) {
    this.own = "";
    this.children = children;
    // A select shows its first option until told otherwise.
    if (children.every((child) => child.value !== undefined)) { this.value = children.length ? children[0].value : ""; }
  }
  appendChild(child) { this.children.push(child); }
  addEventListener(name, listener) { this.listeners[name] = listener; }
  setAttribute(name, value) { this[name] = value; }
  getAttribute(name) { return this[name]; }
  removeAttribute(name) { delete this[name]; }
  scrollIntoView() {}
  fire(name) { return this.listeners[name]({ preventDefault() {} }); }
}

const settle = () => new Promise((resolve) => setImmediate(resolve));

// The page signed in as a teacher of courses 1 and 2, showing course 1.
async function open(role = "teacher", choose = false) {
  const elements = {}, waiting = [], asked = [];
  const job = { state: "idle", warnings: [] };
  const routes = {
    "/api/me": () => ({ accounts: true, csrf_token: "t", choose_password: choose, user: { id: 1, username: "ann", role } }),
    "/api/courses": () => [{ id: 1, title: "Algebra", language: null }, { id: 2, title: "Biology", language: null }],
    "/api/users": () => [
      { id: 5, username: "sam", role: "student" }, { id: 6, username: "sue", role: "student" },
      { id: 7, username: "moodle-course-1", role: "student" }, { id: 8, username: "Moodle-Course-2", role: "student" }],
  };
  for (const [id, student] of [[1, "sam"], [2, "sue"]]) {
    routes[`/api/courses/${id}/teachers`] = () => [];
    routes[`/api/courses/${id}/status`] = () => ({ videos: [{ name: `lecture-${id}.mp4`, size: 1 }], chunks: 1, job });
    routes[`/api/courses/${id}/students`] = () => [{ id: id + 4, username: student, role: "student" }];
    routes[`/api/courses/${id}/language`] = () => ({});
    routes[`/api/courses/${id}/launch-link?days=30`] = () => ({ url: `https://rag.example.edu/launch-${id}` });
    routes[`/api/courses/${id}/ask`] = () => ({ answer: `From course ${id}.`, sources: [], low_relevance: false });
    routes[`/api/courses/${id}/process`] = () => ({});
  }
  const page = {
    held: null,     // answers to URLs that contain this wait for release()
    asked, routes,
    $: (id) => (elements[id] = elements[id] || new Element()),
    async pick(id) { page.$("course").value = String(id); page.$("course").fire("change"); await settle(); },
    async release() { page.held = null; waiting.splice(0).forEach((answer) => answer()); await settle(); },
  };
  const context = {
    document: {
      getElementById: page.$, createElement: () => new Element(),
      createTextNode: (text) => Object.assign(new Element(), { own: text }),
    },
    location: { search: "", reload() {} }, confirm: () => true, console, URLSearchParams, setInterval: () => 1,
    clearInterval() {},
    fetch: async (url, options) => {
      asked.push([(options && options.method) || "GET", url]);
      const body = routes[url]();
      if (page.held && url.includes(page.held)) { await new Promise((resolve) => waiting.push(resolve)); }
      return { ok: true, status: 200, json: async () => body };
    },
  };
  const file = path.join(__dirname, "..", "rag_assistant", "web_static", "app.js");
  vm.runInNewContext(fs.readFileSync(file, "utf8"), context);
  await settle();
  if (!choose) { assert.match(page.$("video-list").textContent, /lecture-1/); }
  return page;
}

const checks = {
  async "only an administrator can preview and import a checked file"(teacher) {
    assert.strictEqual(teacher.$("staff").hidden, true);
    const { $, routes, asked } = await open("administrator");
    assert.strictEqual($("staff").hidden, false);
    $("class-file").files = [{ name: "class.csv", size: 42, arrayBuffer: async () => new ArrayBuffer(42) }];
    const plan = { problems: [{ row: 2, problem: "Unknown course" }], new_accounts: 0,
      existing_accounts: 1, enrollments: 1, ignored_columns: [] };
    routes["/api/users/import/preview"] = () => plan;
    await $("class-check").fire("click");
    assert.strictEqual($("class-import").disabled, true);
    assert.match($("class-problems").textContent, /Row 2: Unknown course/);
    plan.problems = [];
    await $("class-check").fire("click");
    assert.strictEqual($("class-import").disabled, false);
    $("class-file").fire("change");
    assert.strictEqual($("class-import").disabled, true);
    await $("class-check").fire("click");
    routes["/api/users/import"] = () => plan;
    await $("class-import").fire("click");
    assert.strictEqual(asked.filter(([, path]) => path === "/api/users/import").length, 1);
    assert.match($("class-message").textContent, /Imported/);
  },
  async "a first password opens only the password form"() {
    const { $, routes, asked } = await open("student", true);
    assert.deepStrictEqual(asked, [["GET", "/api/me"]]);
    assert.strictEqual($("password-section").hidden, false);
    routes["/api/me/password"] = () => ({});
    await $("password-form").fire("submit");
    assert.deepStrictEqual(asked[1], ["POST", "/api/me/password"]);
  },
  async "the link of the previous course is cleared"(page) {
    page.$("launch-button").fire("click");
    await settle();
    assert.match(page.$("course-message").textContent, /launch-1/);
    await page.pick(2);
    assert.strictEqual(page.$("course-message").textContent, "");
  },
  async "a late link is dropped"(page) {
    page.held = "launch-link";
    page.$("launch-button").fire("click");
    await page.pick(2);
    await page.release();
    assert.strictEqual(page.$("course-message").textContent, "");
  },
  async "a late link is dropped after coming back too"(page) {
    page.held = "launch-link";
    page.$("launch-button").fire("click");
    await page.pick(2);
    await page.pick(1);
    await page.release();
    assert.strictEqual(page.$("course-message").textContent, "");
  },
  async "a late answer to a question is dropped"(page) {
    page.held = "/ask";
    page.$("question").value = "why?";
    page.$("ask-form").fire("submit");
    await page.pick(2);
    await page.release();
    assert.strictEqual(page.$("answer").hidden, true);
    assert.strictEqual(page.$("answer-text").textContent, "");
    assert.strictEqual(page.$("ask-message").textContent, "");
    assert.strictEqual(page.$("ask-button").disabled, false);
  },
  async "a late status is dropped"(page) {
    page.held = "/courses/2/status";
    await page.pick(2);
    await page.pick(1);
    await page.release();
    assert.match(page.$("video-list").textContent, /lecture-1/);
  },
  async "a late list of students is dropped"(page) {
    page.held = "/courses/2/students";
    await page.pick(2);
    await page.pick(1);
    await page.release();
    assert.match(page.$("student-list").textContent, /sam/);
  },
  async "a language is remembered for the course it was set for"(page) {
    page.held = "/language";
    page.$("language").value = "hi";
    page.$("language").fire("change");
    await page.pick(2);
    await page.release();
    assert.strictEqual(page.$("course-message").textContent, "");
    await page.pick(1);
    assert.strictEqual(page.$("language").value, "hi");
    await page.pick(2);
    assert.strictEqual(page.$("language").value, "");
  },
  async "a shared account is offered to its own course only"(page) {
    const offered = () => page.$("student-pick").children.map((option) => option.textContent);
    assert.deepStrictEqual(offered(), ["sue", "moodle-course-1"]);
    await page.pick(2);
    assert.deepStrictEqual(offered(), ["sam", "Moodle-Course-2"]);
  },
};

if (process.argv[2] === undefined) {
  console.log(JSON.stringify(Object.keys(checks)));
} else {
  open().then(checks[process.argv[2]]).catch((e) => { console.error(e); process.exit(1); });
}
