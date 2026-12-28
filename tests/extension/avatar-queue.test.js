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
    advance(ms) {
      const end = now + ms;
      for (;;) {
        const due = timers.filter((t) => t.at <= end).sort((a, b) => a.at - b.at)[0];
        if (!due) break;
        now = due.at;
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
    ThreeAvatarRenderer: class {},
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
  // Lets every promise that can finish do so before the clock moves on.
  const settle = () => new Promise((resolve) => setImmediate(resolve));
  return {
    avatar,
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

test("switching to 2D stops the hidden avatar", async () => {
  const panel = openPanel();
  await panel.say("hello friend");
  await panel.wait(100);
  panel.run("applyMode('2d')");
  assert.equal(panel.avatar.playing, false);
  assert.equal(panel.element("avatar-waiting").style.display, "block");
});

test("in 3D a word with no sign is spelled out", async () => {
  const panel = openPanel();
  await panel.say("hello zorple");
  await panel.wait(500);
  assert.equal(panel.avatar.letters.at(-1), "ZORPLE");
});
