"use strict";

const RIVALS = {
  vector_search: ["Vector search", "Recalls the passages most similar to your message, up to 2,000 tokens."],
  full_history: ["Full history", "Rereads every past session, however long."],
  no_memory: ["No memory", "Starts every session knowing nothing."],
};
const nameOf = (memory) => (memory === "memcache" ? "MemCache" : RIVALS[memory]?.[0] ?? memory);

const $ = (id) => document.getElementById(id);
const app = { status: null, state: null, viewing: null, sending: false, poll: null };

// ------------------------------------------------------------------ server

async function call(method, path, body) {
  let response;
  try {
    response = await fetch(path, {
      method,
      headers: body ? { "Content-Type": "application/json" } : {},
      body: body && JSON.stringify(body),
    });
  } catch {
    throw new Error("The tutor is not running. Start it again, then reload this page.");
  }
  if (!response.ok) {
    const detail = (await response.json().catch(() => ({}))).detail;
    throw new Error(typeof detail === "string" ? detail : `The tutor returned an error (${response.status}).`);
  }
  return response;
}
const get = async (path) => (await call("GET", path)).json();

/** Run an action from a button: one at a time, with its error on screen. */
function act(button, action) {
  button.addEventListener(button.tagName === "FORM" ? "submit" : "click", async (event) => {
    event.preventDefault();
    const control = button.tagName === "FORM" ? button.querySelector("button") : button;
    control.disabled = true;
    showProblem("");
    try { await action(); } catch (error) { showProblem(error.message); }
    control.disabled = false;
  });
}

// ----------------------------------------------------------------- drawing

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function showProblem(text) {
  $("problem").textContent = text;
  $("problem").hidden = !text;
}

/** The small part of Markdown the tutors use. Text is never read as HTML. */
function prose(text) {
  const inline = (line) => line.split(/(\*\*[^*]+\*\*)/).map((part) =>
    /^\*\*[^*]+\*\*$/.test(part) ? el("strong", {}, part.slice(2, -2)) : part);
  const out = [];
  for (const block of text.trim().split(/\n\s*\n/)) {
    let items = null;
    let paragraph = null;
    for (const line of block.split("\n")) {
      const item = line.match(/^\s*(?:([-*•])|(\d+)[.)])\s+(.*)/);
      if (item) {
        const tag = item[1] ? "ul" : "ol";
        if (items?.localName !== tag) {
          items = el(tag);
          if (item[2]) items.start = Number(item[2]);
          out.push(items);
        }
        items.append(el("li", {}, ...inline(item[3])));
        paragraph = null;
      } else {
        if (paragraph) paragraph.append(el("br"));
        else { paragraph = el("p"); out.push(paragraph); }
        paragraph.append(...inline(line.replace(/^#+\s+/, "")));
        items = null;
      }
    }
  }
  return out;
}

const list = (items) => new Intl.ListFormat("en-US").format(items.map(String));
const plural = (n, word) => `${n.toLocaleString("en-US")} ${word}${n === 1 ? "" : "s"}`;

/** Bars share one scale per session, so their lengths can be compared. */
function drawRead(cell, details) {
  cell.querySelector(".read")?.remove();
  if (details.recalled_tokens === undefined) return;
  const tokens = details.recalled_tokens;
  const line = tokens ? `Read ${plural(tokens, "token")} of notes` : "Had no notes to read";
  const bar = el("span", { className: tokens ? "bar" : "bar none" }, el("i"));
  bar.dataset.tokens = tokens;
  const meta = [];
  if (details.seconds !== undefined) meta.push(`${details.seconds} s`);
  if (details.cost_usd) meta.push(`$${details.cost_usd.toFixed(3)}`);
  const suffix = meta.length ? el("span", { className: "meta" }, `, answered in ${meta.join(" for ")}`) : "";
  const read = tokens
    ? el("details", { className: "read" }, el("summary", {}, bar, line, suffix),
        el("div", { className: "notes", tabIndex: 0 }, details.recalled))
    : el("div", { className: "read" }, bar, line, suffix);
  cell.append(read);
  scaleBars();
}

function scaleBars() {
  const bars = [...$("thread").querySelectorAll(".bar")];
  const most = Math.max(1, ...bars.map((bar) => Number(bar.dataset.tokens)));
  for (const bar of bars) bar.firstChild.style.width = `${(100 * bar.dataset.tokens) / most}%`;
}

function replyCell(memory) {
  const answer = el("div", { className: "answer" }, el("p", { className: "waiting" }, "Looking through its notes…"));
  const cell = el("article", { className: "reply" }, el("div", { className: "name" }), answer);
  nameReply(cell, memory);
  return cell;
}

function nameReply(cell, memory) {
  cell.dataset.memory = memory;
  cell.querySelector(".name").textContent = nameOf(memory);
  cell.classList.toggle("other", memory !== "memcache" && memory !== $("rival").value);
}

function fillReply(cell, message) {
  const answer = cell.querySelector(".answer");
  if (message.error) answer.replaceChildren(el("p", { className: "error" }, message.error));
  else answer.replaceChildren(...prose(message.text));
  if (message.details.truncated) answer.append(el("p", { className: "error" }, "This reply was cut off."));
  drawRead(cell, message.details);
}

function exchange(text, rival) {
  const question = el("p", { className: "question" }, text);
  const naive = replyCell(rival);
  const memcache = replyCell("memcache");
  $("thread").append(question, el("div", { className: "replies" }, naive, memcache));
  return { question, naive, memcache };
}

function drawThread(session) {
  const thread = $("thread");
  thread.replaceChildren();
  let cells = null;
  for (const message of session?.messages ?? []) {
    if (message.role === "student") {
      cells = exchange(message.text, $("rival").value);
      for (const side of ["naive", "memcache"]) cells[side].querySelector(".answer").replaceChildren();
    } else {
      // The example's past replies were written for it, not by any agent.
      if (message.role === "naive" && message.details.memory) nameReply(cells.naive, message.details.memory);
      fillReply(cells[message.role], message);
    }
  }
  if (!session?.messages.length) thread.append(opening());
  cells?.question.scrollIntoView({ block: "start" });
}

function opening() {
  const earlier = app.state.sessions.filter((s) => s.status !== "open");
  if (!earlier.length) {
    return el("div", { className: "opening" },
      el("p", {}, "Tell both tutors about yourself: what you want to study, where you’re applying, what worries you."),
      el("p", {}, "Then end the session and start another to see what each one remembers."));
  }
  const box = el("div", { className: "opening" },
    el("p", {}, "This is a new session. Neither tutor can see the earlier ones, only the notes it kept."));
  if (app.state.student.example) {
    for (const question of app.status.questions) {
      box.append(el("button", { type: "button", onclick: () => send(question) }, question));
    }
  }
  return box;
}

const STATUS = {
  open: () => "Open now",
  filing: () => "MemCache is filing it…",
  filed: (s) => (s.facts === null ? "Filed" : `Filed, ${plural(s.facts, "fact")}`),
  failed: () => "MemCache has not filed it",
};

function drawSessions() {
  const { sessions } = app.state;
  $("session-list").replaceChildren(...sessions.map((s) => {
    const date = new Date(s.started_at).toLocaleDateString("en-US", { day: "numeric", month: "long" });
    const button = el("button", { type: "button", onclick: () => view(s.id) },
      el("strong", {}, `Session ${s.number}`), el("small", {}, `${date}. ${STATUS[s.status](s)}`));
    button.setAttribute("aria-current", s.id === app.viewing);
    const item = el("li", {}, button);
    if (s.status === "failed") {
      const retry = el("button", { type: "button" }, "File it again");
      act(retry, async () => { await call("POST", `/api/sessions/${s.id}/file`); await refresh(); });
      item.append(el("div", { className: "failed" }, s.error, retry));
    }
    return item;
  }));

  const open = sessions.find((s) => s.status === "open");
  const next = (sessions.at(-1)?.number ?? 0) + 1;
  const button = $("switch-session");
  button.textContent = open ? "End session" : `Start session ${next}`;
  button.disabled = app.sending || Boolean(open && !open.messages.length);
  const filing = sessions.filter((s) => s.status === "filing").map((s) => s.number);
  $("session-hint").textContent = filing.length
    ? `MemCache doesn’t know about ${filing.length > 1 ? "sessions" : "session"} ${list(filing)} yet. Filing takes about a minute each.`
    : open ? "Ending a session files it, so that both tutors can recall it later." : "";
}

function draw() {
  const { status, state } = app;
  $("model").textContent = `Answering with ${status.model}.`
    + (status.paid ? ` $${status.spent_usd.toFixed(2)} of $${status.max_usd.toFixed(2)} spent.` : " No cost.");
  $("who").hidden = !status.students.length;
  $("student").replaceChildren(...status.students.map((s) =>
    el("option", { value: s.id, selected: s.id === state?.student.id }, s.example ? `${s.name} (example)` : s.name)));
  $("welcome").hidden = Boolean(state);
  $("conversation").hidden = $("sessions").hidden = $("delete").hidden = !state;
  if (!state) return;
  drawSessions();
  const session = state.sessions.find((s) => s.id === app.viewing);
  $("composer").hidden = session?.status !== "open";
}

// ----------------------------------------------------------------- actions

async function refresh() {
  app.status = await get("/api/status");
  if (app.state) app.state = await get(`/api/students/${app.state.student.id}`);
  draw();
  clearTimeout(app.poll);
  if (app.state?.sessions.some((s) => s.status === "filing")) {
    app.poll = setTimeout(() => refresh().catch((error) => showProblem(error.message)), 2000);
  }
}

function view(sessionId) {
  if (app.sending) return;
  app.viewing = sessionId;
  draw();
  drawThread(app.state.sessions.find((s) => s.id === sessionId));
}

async function choose(studentId) {
  await call("POST", `/api/students/${studentId}/sessions`);
  app.state = { student: { id: studentId } };
  localStorage.setItem("student", studentId);
  await refresh();
  view(app.state.sessions.find((s) => s.status === "open").id);
  $("message").focus();
}

async function send(text) {
  text = text.trim();
  if (!text || app.sending) return;
  app.sending = true;
  $("send").disabled = true;
  $("send-error").textContent = "";
  drawSessions();
  const rival = $("rival").value;
  let cells = null;
  try {
    const response = await call("POST", `/api/sessions/${app.viewing}/messages`, { text, rival });
    $("message").value = "";
    $("thread").querySelector(".opening")?.remove();
    cells = exchange(text, rival);
    cells.question.scrollIntoView({ block: "start" });
    const drafts = { naive: "", memcache: "" };
    for await (const event of events(response)) {
      const cell = cells[event.side];
      if (event.type === "recalled") {
        cell.querySelector(".waiting").textContent = "Thinking…";
        drawRead(cell, event);
      } else if (event.type === "text") {
        drafts[event.side] += event.text;
        cell.querySelector(".answer").replaceChildren(...prose(drafts[event.side]));
      } else if (event.type === "done") {
        fillReply(cell, { text: event.text, details: event });
      } else {
        fillReply(cell, { error: event.message, details: {} });
      }
    }
    $("announce").textContent = "Both tutors have replied.";
  } catch (error) {
    $("send-error").textContent = error.message;
    for (const waiting of $("thread").querySelectorAll(".waiting")) waiting.textContent = "No reply arrived.";
  }
  app.sending = false;
  $("send").disabled = false;
  await refresh().catch((error) => showProblem(error.message));
  $("message").focus();
}

async function* events(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    const lines = (rest + value).split("\n");
    rest = lines.pop();
    for (const line of lines) yield JSON.parse(line);
  }
}

function drawRival() {
  $("rival-note").textContent = RIVALS[$("rival").value][1];
  for (const cell of $("thread").querySelectorAll(".reply")) nameReply(cell, cell.dataset.memory);
}

act($("new-student"), async () => {
  const student = await (await call("POST", "/api/students", { name: $("name").value })).json();
  $("name").value = "";
  await choose(student.id);
});
act($("example"), async () => choose((await (await call("POST", "/api/example")).json()).id));
act($("switch-session"), async () => {
  const open = app.state.sessions.find((s) => s.status === "open");
  if (!open) return choose(app.state.student.id);
  await call("POST", `/api/sessions/${open.id}/end`);
  await refresh();
  view(open.id);
});
act($("add"), async () => {
  app.state = null;
  draw();
  $("name").focus();
});
act($("delete"), async () => {
  const { student } = app.state;
  $("confirm-title").textContent = `Delete ${student.name}?`;
  $("confirm").returnValue = "";
  $("confirm").showModal();
  await new Promise((resolve) => $("confirm").addEventListener("close", resolve, { once: true }));
  if ($("confirm").returnValue !== "delete") return;
  await call("DELETE", `/api/students/${student.id}`);
  app.state = null;
  await refresh();
  if (app.status.students.length) await choose(app.status.students[0].id);
});
$("student").addEventListener("change", (event) =>
  choose(event.target.value).catch((error) => showProblem(error.message)));
$("rival").addEventListener("change", drawRival);
$("composer").addEventListener("submit", (event) => { event.preventDefault(); send($("message").value); });
$("message").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    send($("message").value);
  }
});

(async () => {
  try {
    app.status = await get("/api/status");
    $("rival").replaceChildren(...app.status.rivals.map((r) => el("option", { value: r }, RIVALS[r][0])));
    drawRival();
    draw();
    if (app.status.problems.length) {
      showProblem(`MemCache is not ready. ${app.status.problems.join(". ")}`);
    }
    const { students } = app.status;
    const last = students.find((s) => s.id === localStorage.getItem("student")) ?? students[0];
    if (last) await choose(last.id);
  } catch (error) {
    showProblem(error.message);
  }
})();
