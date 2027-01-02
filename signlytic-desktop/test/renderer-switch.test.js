// Switching between the 2D and 3D renderers while a sentence is being signed.
//
// Run with `npm test`. renderer/desktop.js is a page script, so it runs here in
// a vm context with a stand-in page and stand-in renderers. The stand-ins keep
// the one rule that matters: stopQueue does not report the queue as finished.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const SOURCE = fs.readFileSync(path.join(__dirname, "..", "renderer", "desktop.js"), "utf8");
const settle = async () => { for (let i = 0; i < 20; i++) await Promise.resolve(); };

function element() {
  const handlers = {};
  return {
    classList: { toggle() {}, add() {}, remove() {}, contains: () => false },
    addEventListener: (type, fn) => { handlers[type] = fn; },
    click: () => handlers.click({ stopPropagation() {} }),
    getBoundingClientRect: () => ({ width: 400, height: 300 }),
    setAttribute() {}, appendChild() {}, closest: () => element(),
  };
}

// avatarLoads is "ok", "fail" or "wait"; with "wait", call app.finishLoading().
function startApp({ avatarLoads = "ok" } = {}) {
  const started = [];   // "2d:HELLO", in the order the renderers were given them
  const playing = {};   // renderer name -> its finished callback, while signing
  const elements = {};
  let onCaption, finishLoading, loads = 0;

  const renderer = (name) => class {
    playQueue(queue, _onGloss, onDone) {
      started.push(name + ":" + queue.map((s) => s.gloss).join(" "));
      playing[name] = onDone;
    }
    stopQueue() { delete playing[name]; }
    resize() {}
    initScene() {}
    load() {
      loads++;
      if (avatarLoads === "wait") {
        return new Promise((resolve) => {
          finishLoading = () => { this.ready = true; resolve(); };
        });
      }
      this.ready = avatarLoads === "ok";
      return Promise.resolve();
    }
  };

  const context = {
    console: { log() {} }, setTimeout() {},
    SkeletonRenderer2D: renderer("2d"), ThreeAvatarRenderer: renderer("3d"),
    document: {
      getElementById: (id) => (elements[id] ??= element()),
      createElement: element, addEventListener() {},
    },
    addEventListener() {},
    signlyticSigns: {
      buildQueue: async (text) => {
        const glosses = text.split(" ");
        return { glosses, queue: glosses.map((gloss) => ({ gloss, frames: [null] })) };
      },
    },
    signlytic: {
      onCaptionText: (cb) => { onCaption = cb; },
      sendManualText() {}, notifyAvatarReady() {},
      window: { onPosition() {} },
      speed: { get: async () => ({ speed: 1 }) },
      update: { check: async () => null },
      captions: {
        onStatus() {}, capabilities: async () => ({ supported: true }),
        getMicAudio: async () => ({ enabled: false }),
      },
    },
  };
  context.window = context;
  vm.runInNewContext(SOURCE, context);

  return {
    started,
    say: async (text) => { onCaption({ text, source: "test" }); await settle(); },
    switchTo: async (mode) => { elements["mode-" + mode].click(); await settle(); },
    finish: async (name) => { const done = playing[name]; delete playing[name]; done(); await settle(); },
    finishLoading: async () => { finishLoading(); await settle(); },
    isPlaying: (name) => name in playing,
    loads: () => loads,
  };
}

test("switching to 3D part way signs the sentence again, then the waiting ones", async () => {
  const app = startApp();
  await app.say("ONE TWO");
  await app.say("THREE");
  await app.switchTo("3d");
  assert.deepEqual(app.started, ["2d:ONE TWO", "3d:ONE TWO"]);
  assert.equal(app.isPlaying("2d"), false);
  await app.finish("3d");
  assert.deepEqual(app.started, ["2d:ONE TWO", "3d:ONE TWO", "3d:THREE"]);
});

test("switching back to 2D part way also carries on", async () => {
  const app = startApp();
  await app.switchTo("3d");
  await app.say("ONE");
  await app.switchTo("2d");
  await app.finish("2d");
  await app.say("TWO");
  assert.deepEqual(app.started, ["3d:ONE", "2d:ONE", "2d:TWO"]);
});

test("a sentence that arrives while the avatar loads waits for it", async () => {
  const app = startApp({ avatarLoads: "wait" });
  await app.switchTo("3d");
  await app.say("ONE");
  assert.deepEqual(app.started, []);
  await app.finishLoading();
  assert.deepEqual(app.started, ["3d:ONE"]);
  assert.equal(app.loads(), 1);
});

test("switching back before the avatar has loaded signs the sentence once, in 2D", async () => {
  const app = startApp({ avatarLoads: "wait" });
  await app.say("ONE");
  await app.switchTo("3d");
  await app.switchTo("2d");
  await app.finishLoading();
  assert.deepEqual(app.started, ["2d:ONE", "2d:ONE"]);
  assert.equal(app.isPlaying("3d"), false);
});

test("if the avatar cannot load, going back to 2D still signs", async () => {
  const app = startApp({ avatarLoads: "fail" });
  await app.say("ONE");
  await app.switchTo("3d");
  await app.switchTo("2d");
  await app.say("TWO");
  assert.deepEqual(app.started, ["2d:ONE", "2d:TWO"]);
});

test("switching with nothing being signed starts nothing", async () => {
  const app = startApp();
  await app.say("ONE");
  await app.finish("2d");
  await app.switchTo("3d");
  assert.deepEqual(app.started, ["2d:ONE"]);
});
