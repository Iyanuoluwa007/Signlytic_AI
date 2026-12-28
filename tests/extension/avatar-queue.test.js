// How the 3D avatar plays a queue of signs, checked against the real source.
//
// Two faults shipped in 0.4.6. In 3D each new caption cut off the sign being
// played, so live captions were mostly lost. And a word with no sign showed
// nothing in 3D, while 2D spelled it out.
//
// These tests load avatar3d.js and overlay.js into a fake page: no Chrome, no
// WebGL and no sign data. Frames here are made up. Time is a fake clock.
//
// Run with: node --test tests/extension/avatar-queue.test.js

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const OVERLAY_DIR = path.join(__dirname, "..", "..", "signlytic-extension", "overlay");
const AVATAR = fs.readFileSync(path.join(OVERLAY_DIR, "avatar3d.js"), "utf8").replace(/^\uFEFF/, "");
const OVERLAY = fs.readFileSync(path.join(OVERLAY_DIR, "overlay.js"), "utf8");

function fakeClock() {
  let now = 0;
  let nextId = 1;
  let timers = [];
  const add = (fn, ms = 0, every = 0) => {
    timers.push({ id: nextId, fn, at: now + ms, every });
    return nextId++;
  };
  const cancel = (id) => { timers = timers.filter((t) => t.id !== id); };
  return {
    setTimeout: (fn, ms) => add(fn, ms),
    setInterval: (fn, ms) => add(fn, ms, ms),
    clearTimeout: cancel,
    clearInterval: cancel,
    now: () => now,
    spend(ms) { now += ms; },   // time a callback takes to run
    advance(ms) {
      const end = now + ms;
      for (;;) {
        const due = timers.filter((t) => t.at <= end).sort((a, b) => a.at - b.at)[0];
        if (!due) break;
        now = Math.max(now, due.at);
        if (due.every) due.at += due.every;
        else cancel(due.id);
        due.fn();
      }
      now = end;
    },
  };
}

// The real renderer class, with drawing replaced by a record of what it drew.
function loadAvatar(clock) {
  const sandbox = {
    console, setTimeout: clock.setTimeout, clearTimeout: clock.clearTimeout,
    Date: { now: clock.now }, AbortController,
    THREE: new Proxy({}, { get: () => class { set() { return this; } } }),
  };
  sandbox.window = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(AVATAR, sandbox);
  const avatar = new sandbox.ThreeAvatarRenderer({}, {});
  avatar.ready = true;
  avatar.drawn = [];
  avatar.letters = [];
  avatar.applyFrame = (frame) => { if (frame) avatar.drawn.push(frame); };
  avatar.resetPose = () => {};
  avatar._showLetters = (word) => avatar.letters.push(word);
  avatar.page = sandbox;
  return avatar;
}

const sign = (gloss, frames = 5) => ({ gloss, frames: Array(frames).fill(gloss) });
const missing = (gloss) => ({ gloss, frames: Array(20).fill(null) });
const glosses = (drawn) => drawn.filter((g, i) => g !== drawn[i - 1]);

test("signs added while one is playing are signed after it, without cutting it off", () => {
  const clock = fakeClock();
  const avatar = loadAvatar(clock);
  const highlighted = [];
  let done = 0;
  avatar.playQueue([sign("HELLO"), sign("FRIEND")], (i) => highlighted.push(i), () => done++);
  clock.advance(100);
  assert.equal(avatar.playing, true);
  assert.equal(avatar.appendQueue([sign("TOMORROW")]), 0);
  clock.advance(5000);
  assert.deepEqual(glosses(avatar.drawn), ["HELLO", "FRIEND", "TOMORROW"]);
  assert.equal(avatar.drawn.length, 15, "some frames were lost or repeated");
  assert.deepEqual(highlighted, [0, 1, 2]);
  assert.equal(done, 1);
  assert.equal(avatar.playing, false);
});

test("when too many signs wait, the oldest waiting ones are dropped and the count returned", () => {
  const clock = fakeClock();
  const avatar = loadAvatar(clock);
  avatar.playQueue([sign("NOW"), sign("A"), sign("B")]);
  clock.advance(50);
  assert.equal(avatar.appendQueue([sign("C"), sign("D")], 3), 1);
  clock.advance(5000);
  assert.deepEqual(glosses(avatar.drawn), ["NOW", "B", "C", "D"]);
});

test("signs already played do not keep their frames", () => {
  const clock = fakeClock();
  const avatar = loadAvatar(clock);
  avatar.playQueue([sign("ONE"), sign("TWO")]);
  clock.advance(6 * 1000);
  avatar.playQueue([sign("ONE"), sign("TWO", 500)]);
  clock.advance(1000);
  avatar.appendQueue([sign("THREE")]);
  assert.equal(avatar._queue[0].frames.length, 0);
  assert.equal(avatar._queue[1].frames.length, 500);
});

test("nothing is added when nothing is playing, or after stopping", () => {
  const clock = fakeClock();
  const avatar = loadAvatar(clock);
  assert.equal(avatar.appendQueue([sign("A")]), -1);
  avatar.playQueue([sign("A"), sign("B")]);
  clock.advance(50);
  avatar.stopQueue();
  assert.equal(avatar.playing, false);
  assert.equal(avatar.appendQueue([sign("C")]), -1);
});

test("a word with no sign is spelled out, and the letters go when the next sign starts", () => {
  const clock = fakeClock();
  const avatar = loadAvatar(clock);
  avatar.playQueue([sign("HELLO"), missing("ZORPLE"), sign("FRIEND")]);
  avatar.letters.length = 0;
  clock.advance(5000);
  assert.deepEqual(avatar.letters, [null, "ZORPLE", null, null]);
});

test("letters are taken away when they were the last thing signed, and on stopping", () => {
  const clock = fakeClock();
  const avatar = loadAvatar(clock);
  avatar.playQueue([missing("ZORPLE")]);
  clock.advance(5000);
  assert.equal(avatar.letters.at(-1), null);
  avatar.playQueue([missing("ZORPLE")]);
  clock.advance(100);
  assert.equal(avatar.letters.at(-1), "ZORPLE");
  avatar.stopQueue();
  assert.equal(avatar.letters.at(-1), null);
});

// ---------------------------------------------------------------------------
// The extension's panel
// ---------------------------------------------------------------------------

// A page element with just enough behaviour for the row of words.
function element() {
  const el = {
    className: "", textContent: "", style: {}, dataset: {}, children: [], parentNode: null,
    classList: { add() {}, remove() {}, toggle(name, on) { el[name] = on; }, contains: () => false },
    appendChild(child) { child.parentNode = el; el.children.push(child); return child; },
    remove() { el.parentNode.children = el.parentNode.children.filter((c) => c !== el); el.parentNode = null; },
    addEventListener() {}, setAttribute() {}, getAttribute: () => null, querySelectorAll: () => [],
    querySelector: () => element(), getBoundingClientRect: () => ({ width: 320, height: 200 }),
    getContext: () => new Proxy({}, { get: () => () => ({ width: 1 }), set: () => true }),
  };
  Object.defineProperty(el, "innerHTML", { get: () => "", set() { el.children = []; } });
  return el;
}

// The panel in 3D mode. Each word of a caption is its own sign; looking a sign
// up takes `lookupMs(gloss)`, and words starting with Z have none.
function openPanel({ lookupMs = () => 0 } = {}) {
  const clock = fakeClock();
  const elements = {};
  const avatar = loadAvatar(clock);
  avatar.initScene = () => {};
  const sandbox = {
    console, URL, Promise, AbortSignal,
    setTimeout: clock.setTimeout, clearTimeout: clock.clearTimeout,
    setInterval: clock.setInterval, clearInterval: clock.clearInterval,
    requestAnimationFrame: () => 0, performance: { now: clock.now },
    location: { hash: "" }, indexedDB: { open: () => ({}) },
    fetch: () => new Promise(() => {}),
    ResizeObserver: class { observe() {} disconnect() {} },
    MutationObserver: class { observe() {} disconnect() {} },
    document: {
      getElementById: (id) => (elements[id] ||= element()),
      createElement: () => element(),
      querySelectorAll: () => [], querySelector: () => element(),
      addEventListener() {}, body: element(), documentElement: element(),
    },
    chrome: {
      runtime: { getURL: (f) => f, sendMessage() {} },
      storage: { local: { get() {}, remove() {}, set() {} }, sync: { get() {}, set() {} }, onChanged: { addListener() {} } },
    },
    ThreeAvatarRenderer: class {}, SignBlend: avatar.page.SignBlend,
    addEventListener() {}, parent: { postMessage() {} },
    loadConverter: async () => ({ textToGloss: (text) => text.toUpperCase().split(" ") }),
    avatar, lookup: (gloss) => new Promise((resolve) => {
      const reply = () => resolve(gloss.startsWith("Z") ? null : Array(10).fill(gloss));
      const ms = lookupMs(gloss);
      if (ms) clock.setTimeout(reply, ms); else reply();
    }),
  };
  sandbox.window = sandbox;
  vm.createContext(sandbox);
  // A script run this way cannot use import(), so the converter is handed over.
  assert.equal(OVERLAY.split("import(modUrl)").length, 2, "the converter is no longer loaded with import(modUrl)");
  vm.runInContext(OVERLAY.replace("import(modUrl)", "loadConverter(modUrl)"), sandbox);
  vm.runInContext("renderMode = '3d'; avatarLoaded = true; avatarRenderer = avatar; loadSignFrames = lookup; frameToken = 'token';", sandbox);
  const drawn2d = [];
  sandbox.note2d = (gloss) => { if (gloss !== drawn2d.at(-1)) drawn2d.push(gloss); };
  vm.runInContext("drawFrame2d = (frame, gloss) => note2d(gloss);", sandbox);
  // Lets every promise that can finish do so before the clock moves on.
  const settle = () => new Promise((resolve) => setImmediate(resolve));
  return {
    avatar,
    signed2d: () => drawn2d,
    words: () => elements["gloss-row"].children.map((c) => c.textContent),
    activeWord: () => elements["gloss-row"].children.filter((c) => c.active).map((c) => c.textContent),
    element: (id) => elements[id],
    say: async (text, source = "captions") => { sandbox.handleTranslate(text, source); await settle(); },
    send: (msg) => { sandbox.msg = { ...msg, token: "token" }; vm.runInContext("handleMessage(msg)", sandbox); },
    run: (code) => vm.runInContext(code, sandbox),
    wait: async (ms) => { for (let t = 0; t < ms; t += 20) { clock.advance(20); await settle(); } },
  };
}

test("in 3D a new caption waits for the one being signed", async () => {
  const panel = openPanel();
  await panel.say("hello friend");
  await panel.wait(200);
  await panel.say("see tomorrow");
  assert.deepEqual(panel.words(), ["HELLO", "FRIEND", "SEE", "TOMORROW"]);
  await panel.wait(5000);
  assert.deepEqual(glosses(panel.avatar.drawn), ["HELLO", "FRIEND", "SEE", "TOMORROW"]);
});

test("in 3D typed text replaces what is being signed", async () => {
  const panel = openPanel();
  await panel.say("hello friend");
  await panel.wait(100);
  await panel.say("stop", "manual");
  assert.deepEqual(panel.words(), ["STOP"]);
  await panel.wait(3000);
  assert.deepEqual(glosses(panel.avatar.drawn), ["HELLO", "STOP"]);
});

test("captions are signed in the order they arrived, even when a sign is slow to load", async () => {
  const panel = openPanel({ lookupMs: (gloss) => (gloss === "SLOW" ? 2000 : 0) });
  await panel.say("slow");
  await panel.say("quick");
  await panel.wait(5000);
  assert.deepEqual(glosses(panel.avatar.drawn), ["SLOW", "QUICK"]);
});

test("slow lookups overlap, so they do not add up from one caption to the next", async () => {
  const panel = openPanel({ lookupMs: () => 1000 });
  await panel.say("one two three");
  await panel.say("four five");
  await panel.say("six");
  await panel.wait(1100);
  assert.deepEqual(panel.words(), ["ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX"]);
});

test("the highlighted word is the one being signed, also after waiting signs were dropped", async () => {
  const panel = openPanel();
  await panel.say("now " + Array.from({ length: 20 }, (_, i) => "a" + i).join(" "));
  await panel.wait(100);
  await panel.say(Array.from({ length: 20 }, (_, i) => "b" + i).join(" "));
  assert.equal(panel.words().length, 31, "the row should hold the current sign and 30 waiting");
  for (let i = 0; i < 20; i++) {
    await panel.wait(200);
    assert.deepEqual(panel.activeWord(), [panel.avatar.drawn.at(-1)]);
  }
});

test("a new video drops signs that are playing, and captions still being looked up", async () => {
  const panel = openPanel({ lookupMs: (gloss) => (gloss === "SLOW" ? 1000 : 0) });
  await panel.say("hello friend");
  await panel.wait(100);
  await panel.say("slow");
  await panel.say("behind");
  panel.send({ type: "CLEAR_QUEUE" });
  assert.equal(panel.element("avatar-waiting").style.display, "block");
  await panel.wait(3000);
  assert.deepEqual(glosses(panel.avatar.drawn), ["HELLO"]);
  await panel.say("again");
  await panel.wait(1000);
  assert.deepEqual(glosses(panel.avatar.drawn), ["HELLO", "AGAIN"]);
});

test("switching to 2D stops the hidden avatar and signs the rest in 2D", async () => {
  const panel = openPanel();
  await panel.say("hello friend tomorrow");
  await panel.wait(600);
  assert.deepEqual(glosses(panel.avatar.drawn), ["HELLO", "FRIEND"]);
  panel.run("applyMode('2d')");
  assert.equal(panel.avatar.playing, false);
  assert.equal(panel.element("avatar-waiting").style.display, "block");
  // The choice is saved, and comes back to the panel as a settings change.
  panel.send({ type: "SETTINGS_CHANGED", settings: { renderMode: "2d" } });
  await panel.wait(200);
  assert.deepEqual(panel.words(), ["FRIEND", "TOMORROW"]);
  await panel.wait(2000);
  assert.deepEqual(panel.signed2d(), ["FRIEND", "TOMORROW"]);
});

test("switching to 3D carries on with what 2D had left to sign", async () => {
  const panel = openPanel();
  panel.run("applyMode('2d')");
  await panel.say("hello friend tomorrow");
  await panel.wait(600);
  panel.run("applyMode('3d')");
  await panel.wait(3000);
  assert.deepEqual(panel.signed2d(), ["HELLO", "FRIEND"]);
  assert.deepEqual(glosses(panel.avatar.drawn), ["FRIEND", "TOMORROW"]);
});

test("a new speed applies to the sentence being signed in 2D, without losing it", async () => {
  const panel = openPanel();
  panel.run("applyMode('2d')");
  await panel.say("hello friend");
  await panel.wait(100);
  panel.send({ type: "SETTINGS_CHANGED", settings: { renderMode: "2d", signSpeed: 2 } });
  await panel.wait(420);   // two signs of 10 frames at 50 a second
  assert.deepEqual(panel.signed2d(), ["HELLO", "FRIEND"]);
});

// ---------------------------------------------------------------------------
// Loading an avatar
// ---------------------------------------------------------------------------

// The panel before any avatar has loaded. Each load waits for finish(ok).
function openPanelWithoutAvatar() {
  const panel = openPanel();
  const loads = [];
  panel.avatar.ready = false;
  panel.avatar.gender = "male";
  panel.avatar.changeGender = (gender) => new Promise((resolve) => {
    panel.avatar.gender = gender;
    loads.push({ gender, finish: (ok) => { panel.avatar.ready = ok; resolve(ok); } });
  });
  panel.run("ThreeAvatarRenderer = function () { return avatar; }; avatarRenderer = null; avatarLoaded = false; renderMode = '2d';");
  return { ...panel, loads };
}

test("choosing the other avatar during the first download loads it afterwards", async () => {
  const panel = openPanelWithoutAvatar();
  panel.send({ type: "INIT", settings: { renderMode: "3d", avatarGender: "male" } });
  panel.send({ type: "SETTINGS_CHANGED", settings: { renderMode: "3d", avatarGender: "female" } });
  assert.deepEqual(panel.loads.map((l) => l.gender), ["male"], "two downloads at once");
  panel.loads[0].finish(true);
  await panel.wait(20);
  assert.deepEqual(panel.loads.map((l) => l.gender), ["male", "female"]);
  panel.loads[1].finish(true);
  await panel.wait(20);
  assert.equal(panel.run("avatarLoaded"), true);
  assert.equal(panel.element("gender-badge").textContent, "female");
});

test("if the avatar cannot be loaded, signing goes on in 2D with a plain message", async () => {
  const panel = openPanelWithoutAvatar();
  panel.send({ type: "INIT", settings: { renderMode: "3d" } });
  await panel.say("hello friend");
  await panel.wait(100);
  panel.loads[0].finish(false);
  await panel.wait(1000);
  assert.equal(panel.run("renderMode"), "2d");
  assert.equal(panel.element("canvas-2d").style.display, "block");
  assert.equal(panel.element("canvas-3d-container").style.display, "none");
  assert.deepEqual(panel.signed2d(), ["HELLO", "FRIEND"]);
});

test("if the avatar cannot be loaded, the panel says so in plain words", async () => {
  const panel = openPanelWithoutAvatar();
  panel.send({ type: "INIT", settings: { renderMode: "3d" } });
  panel.loads[0].finish(false);
  await panel.wait(20);
  assert.equal(panel.element("status-text").textContent, "3D avatar could not be loaded, using 2D");
});

// The renderer's own load(), with the saved copy, the network and the model
// reader replaced. "bad" and "nonsense" are damaged files: the reader reports
// the first and throws on the second.
async function loadModel({ saved, download, canDelete = true }) {
  const { page, constructor: Renderer } = loadAvatar(fakeClock());
  const log = [];
  const cache = { file: saved };
  page.console = { log() {}, warn() {}, error() {} };
  page.glbCacheGet = async () => cache.file || null;
  page.glbCacheSet = async (key, file) => { cache.file = file; };
  page.glbCacheDelete = async () => { if (canDelete) cache.file = null; return canDelete; };
  page.glbCacheDeleteLegacy = () => {};
  page.fetch = async () => {
    log.push("download");
    let sent = false;
    return { ok: true, headers: { get: () => null }, body: { getReader: () => ({ read: async () => (sent ? { done: true } : (sent = true, { value: download })) }) } };
  };
  page.Blob = class { constructor(parts) { this.parts = parts; } async arrayBuffer() { return this.parts[0]; } };
  page.THREE = { Clock: class {}, GLTFLoader: class {
    parse(file, _path, onLoad, onError) {
      if (file === "nonsense") throw new SyntaxError("not JSON");
      if (file === "bad") onError(new Error("damaged")); else onLoad({});
    }
  } };
  const avatar = new Renderer({}, {});
  avatar._onGLTFLoaded = () => { avatar.ready = true; avatar.loading = false; };
  const ok = await avatar.load();
  return { ok, log, cache, avatar };
}

test("a damaged saved model is deleted and downloaded again", async () => {
  for (const saved of ["bad", "nonsense"]) {
    const { ok, log, cache } = await loadModel({ saved, download: "good" });
    assert.equal(ok, true);
    assert.deepEqual(log, ["download"]);
    assert.equal(cache.file, "good");
  }
});

test("a damaged download is not kept, is not retried for ever, and can be tried again", async () => {
  for (const saved of [null, "bad"]) {
    const { ok, log, cache, avatar } = await loadModel({ saved, download: "nonsense" });
    assert.equal(ok, false);
    assert.deepEqual(log, ["download"]);
    assert.equal(cache.file, null);
    assert.equal(avatar.loading, false);
  }
  const stuck = await loadModel({ saved: "bad", download: "good", canDelete: false });
  assert.equal(stuck.ok, false);
  assert.deepEqual(stuck.log, []);
});

// Runs one download against a pretend server. Each try is a list of pieces,
// [milliseconds to wait, bytes]; after its last piece a "stuck" try sends no more.
async function download(tries) {
  const clock = fakeClock();
  const { page } = loadAvatar(clock);
  let used = 0;
  page.Blob = class { constructor(parts) { this.parts = parts; } async arrayBuffer() { return this.parts.reduce((n, p) => n + p.length, 0); } };
  page.fetch = async (_url, { signal }) => {
    const pieces = [...tries[used++]];
    return { ok: true, headers: { get: () => null }, body: { getReader: () => ({ read: () => new Promise((resolve, reject) => {
      signal.addEventListener("abort", () => reject(new Error("aborted")));
      const next = pieces.shift();
      if (!next) resolve({ done: true });
      else if (next !== "stuck") clock.setTimeout(() => resolve({ value: { length: next[1] } }), next[0]);
    }) }) } };
  };
  let result;
  page.downloadModel("model").then((size) => { result = { size }; }, (err) => { result = { failed: err.message }; });
  for (let t = 0; t < 600 && !result; t++) { clock.advance(500); await new Promise(setImmediate); }
  return { ...result, used, seconds: clock.now() / 1000 };
}

const KB = 1024;
test("a download that stops part way is tried again", async () => {
  const { size, used, seconds } = await download([[[100, 250 * KB], "stuck"], [[100, 3500 * KB]]]);
  assert.equal(size, 3500 * KB);
  assert.equal(used, 2);
  assert.ok(seconds < 13, `took ${seconds} s`);
});

test("a download that only trickles is tried again", async () => {
  const trickle = Array(300).fill([1000, 10 * KB]);
  const { size, used } = await download([trickle, [[100, 3500 * KB]]]);
  assert.equal(size, 3500 * KB);
  assert.equal(used, 2);
});

test("a download that stalls twice fails, so the panel can fall back to 2D", async () => {
  const { failed, used, seconds } = await download([["stuck"], ["stuck"]]);
  assert.equal(failed, "aborted");
  assert.equal(used, 2);
  assert.ok(seconds < 22, `took ${seconds} s`);
});

test("a slow but steady download is left to finish", async () => {
  const { size, used } = await download([Array(140).fill([1000, 25 * KB])]);
  assert.equal(size, 3500 * KB);
  assert.equal(used, 1);
});

test("changing avatar releases the old model's shapes and textures", async () => {
  const avatar = loadAvatar(fakeClock());
  const released = [];
  const part = (name, extra) => ({ dispose: () => released.push(name), ...extra });
  const texture = part("texture", { isTexture: true });
  const mesh = { isMesh: true, geometry: part("shape"), skeleton: part("skeleton"), material: part("material", { map: texture, name: "skin" }) };
  avatar.model = { traverse: (visit) => [{}, mesh, { ...mesh, material: [mesh.material], skeleton: null }].forEach(visit) };
  avatar.scene = { remove: () => released.push("model") };
  avatar.load = async () => true;
  assert.equal(await avatar.changeGender("female"), true);
  assert.equal(avatar.model, null);
  assert.deepEqual(released, ["model", "shape", "skeleton", "texture", "material", "shape", "texture", "material"]);
});

test("time spent drawing does not slow signing down", () => {
  const clock = fakeClock();
  const avatar = loadAvatar(clock);
  avatar.applyFrame = (frame) => { avatar.drawn.push(frame); clock.spend(10); };
  avatar.playQueue([sign("LONG", 100)]);
  clock.advance(100 * 40 + 20);
  assert.equal(avatar.drawn.length, 100);
});

test("after a pause signing carries on at the normal speed, without rushing to catch up", () => {
  const clock = fakeClock();
  const avatar = loadAvatar(clock);
  avatar.playQueue([sign("LONG", 100)]);
  clock.advance(400);
  avatar.pause();
  clock.advance(5000);
  const before = avatar.drawn.length;
  avatar.resume();
  clock.advance(400);
  assert.equal(avatar.drawn.length - before, 10);
});

test("in 3D a word with no sign is spelled out", async () => {
  const panel = openPanel();
  await panel.say("hello zorple");
  await panel.wait(500);
  assert.equal(panel.avatar.letters.at(-1), "ZORPLE");
});
