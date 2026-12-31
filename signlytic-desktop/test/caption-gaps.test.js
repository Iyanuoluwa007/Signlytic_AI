// Tests for the two ways a spoken sentence used to be missed:
//   - the first sentence after Live Captions opened was taken for old speech;
//   - the last sentence before a pause was never released, because Live
//     Captions adds its full stop only once more is said.
//
// As in caption-assembler.test.js, time is passed in by hand and every buffer
// is made-up English text.

const test = require("node:test");
const assert = require("node:assert/strict");

const { CaptionAssembler } = require("../main/captions/caption-assembler");
const { CaptionStream } = require("../main/captions/caption-stream");

// Plays [time, buffer] steps, repeating the current buffer every 600 ms as the
// settle timer in caption-stream.js does, and returns everything released.
function play(a, steps, until) {
  const out = [];
  let i = 0;
  let buffer = null;
  for (let t = steps[0][0]; t <= until; t += 100) {
    while (i < steps.length && steps[i][0] <= t) {
      buffer = steps[i++][1];
      out.push(...a.push(buffer, t));
    }
    if (t % 600 === 0) out.push(...a.push(buffer, t));
  }
  return out;
}

function empty(options) {
  const a = new CaptionAssembler(options);
  a.startEmpty();
  return a;
}

test("the first sentence is released when the window was empty at the start", () => {
  const a = empty();
  assert.deepEqual(play(a, [[0, "Good morning."]], 5000), ["Good morning."]);
});

test("startEmpty after captions have begun changes nothing", () => {
  const a = new CaptionAssembler();
  assert.deepEqual(a.push("Old speech here.", 0), []);
  a.startEmpty();
  assert.deepEqual(play(a, [[100, "Old speech here."]], 9000), []);
});

test("the reader's idle status marks the window as empty", () => {
  const s = new CaptionStream();
  const out = [];
  s.on("sentence", (x) => out.push(x));
  s._onRecord({ type: "status", state: "attached", detail: "reading captions" });
  s._onRecord({ type: "status", state: "idle", detail: "Ready to show live captions" });
  s._onRecord({ type: "caption", text: "Good morning. My family" });
  assert.deepEqual(out, ["Good morning."]);
});

test("without the idle status the first buffer is still old speech", () => {
  const s = new CaptionStream();
  const out = [];
  s.on("sentence", (x) => out.push(x));
  s._onRecord({ type: "status", state: "attached", detail: "reading captions" });
  s._onRecord({ type: "caption", text: "Good morning. My family" });
  assert.deepEqual(out, []);
});

test("the last words before a pause are released without a full stop", () => {
  const a = empty({ fragmentMs: 2000 });
  assert.deepEqual(a.push("My friend is coming home tomorrow", 1000), []);
  assert.deepEqual(a.push("My friend is coming home tomorrow", 2999), []);
  assert.deepEqual(a.push("My friend is coming home tomorrow", 3000), [
    "My friend is coming home tomorrow",
  ]);
  assert.deepEqual(a.push("My friend is coming home tomorrow", 60_000), []);
});

test("words that keep arriving are not cut into pieces", () => {
  const a = empty();
  const out = play(a, [
    [0, "My"], [1500, "My friend"], [3000, "My friend is coming"],
    [4500, "My friend is coming home tomorrow. The"],
  ], 5000);
  assert.deepEqual(out, ["My friend is coming home tomorrow."]);
});

test("a full stop added after the release does not sign it twice", () => {
  const a = empty();
  const out = play(a, [
    [0, "My friend is coming home tomorrow"],
    [6000, "My friend is coming home tomorrow. The weather"],
    [6400, "My friend is coming home tomorrow. The weather is good today"],
  ], 12_000);
  assert.deepEqual(out, ["My friend is coming home tomorrow", "The weather is good today"]);
});

test("a pause in the middle of a sentence releases the rest, not the whole", () => {
  const a = empty();
  const out = play(a, [
    [0, "My family is"], [5000, "My family is happy today."],
  ], 12_000);
  assert.deepEqual(out, ["My family is", "happy today."]);
});

test("two pauses in one sentence give three parts, even a one-word part", () => {
  const a = empty();
  const out = play(a, [
    [0, "We are going"], [4000, "We are going to work"], [8000, "We are going to work tomorrow. And"],
  ], 8500);
  assert.deepEqual(out, ["We are going", "to work", "tomorrow."]);
});

test("a word corrected after the release is not signed again", () => {
  const a = empty();
  const out = play(a, [
    [0, "I will meet you at the shop"], [4000, "I will meet you at the shops. Then we eat. And"],
  ], 5000);
  assert.deepEqual(out, ["I will meet you at the shop", "Then we eat."]);
});

test("released words later split over two sentences are not signed again", () => {
  const a = empty();
  const out = play(a, [
    [0, "My family is happy today my friend"],
    [4000, "My family is happy today. My friend is coming home. And"],
  ], 5000);
  assert.deepEqual(out, ["My family is happy today my friend", "is coming home."]);
});

test("contractions and decimals do not upset where the rest begins", () => {
  const a = empty();
  const out = play(a, [
    [0, "It's 3.50 and I don't"], [4000, "It's 3.50, and I don't have it. So"],
  ], 5000);
  assert.deepEqual(out, ["It's 3.50 and I don't", "have it."]);
});

test("a stray single word is not released", () => {
  const a = empty();
  assert.deepEqual(play(a, [[0, "Um"]], 9000), []);
});

test("an unfinished sentence already on screen is not replayed", () => {
  const a = new CaptionAssembler();
  const old = "We are going to work. My friend is coming home tomorrow";
  // Unchanged after attaching, so nobody is still saying it: old speech.
  const out = play(a, [[0, old], [9000, old + ". Thank you for your help. See"]], 9500);
  assert.deepEqual(out, ["Thank you for your help."]);
});

test("a sentence still being spoken when attaching is released whole", () => {
  const a = new CaptionAssembler();
  const out = play(a, [[0, "My friend is"], [800, "My friend is coming home tomorrow"]], 9000);
  assert.deepEqual(out, ["My friend is coming home tomorrow"]);
});

test("losing the full stop again does not repeat a released sentence", () => {
  const a = empty();
  const out = play(a, [
    [0, "Please take a seat."], [3000, "Please take a seat"],
  ], 9000);
  assert.deepEqual(out, ["Please take a seat."]);
});

test("reset forgets words released before a pause", () => {
  const a = empty();
  play(a, [[0, "My family is"]], 5000);
  a.reset();
  a.startEmpty();
  assert.deepEqual(a.push("My family is happy today. And", 6000), ["My family is happy today."]);
});

// The sequence that showed both faults in the real window, typed out by hand.
test("both sentences either side of a longer one are signed", () => {
  const a = empty();
  const g = "Good morning.\n";
  const out = play(a, [
    [0, g.trim()], [2100, g + "My family."], [2500, g + "My family is."],
    [3000, g + "My family is happy today"], [6300, g + "My family is happy today my"],
    [6700, g + "My family is happy today my friend"],
    [7200, g + "My family is happy today. My friend is."],
    [7600, g + "My family is happy today. My friend is coming home"],
    [8400, g + "My family is happy today. My friend is coming home tomorrow"],
  ], 30_000);
  assert.deepEqual(out, [
    "Good morning.", "My family is happy today", "My friend is coming home tomorrow",
  ]);
});

test("a refused macOS permission leaves the helper's own message showing", () => {
  const { EventEmitter } = require("node:events");
  const realPlatform = Object.getOwnPropertyDescriptor(process, "platform");
  const realSpawn = CaptionStream._spawnMacHelper;
  const proc = new EventEmitter();
  proc.stdout = new EventEmitter();
  proc.stdout.setEncoding = () => {};
  proc.stderr = new EventEmitter();
  proc.stderr.setEncoding = () => {};
  proc.kill = () => {};
  Object.defineProperty(process, "platform", { value: "darwin" });
  CaptionStream._spawnMacHelper = () => proc;
  const s = new CaptionStream();
  try {
    const seen = [];
    s.on("status", (x) => seen.push(x));
    s._wanted = true;
    s._spawn();
    const message = "macOS has not granted screen recording. Allow Signlytic AI under System Settings, Privacy and Security, Screen and System Audio Recording, then start captions again.";
    proc.stdout.emit("data", JSON.stringify({ type: "error", message }) + "\n");
    proc.emit("exit", 5);
    const last = seen[seen.length - 1];
    assert.equal(last.state, "error");
    assert.equal(last.detail, message);
    assert.equal(s._wanted, false);
  } finally {
    s.stop();
    CaptionStream._spawnMacHelper = realSpawn;
    Object.defineProperty(process, "platform", realPlatform);
  }
});

test("a refused macOS permission with no message still names the permission", () => {
  const s = new CaptionStream();
  const realPlatform = Object.getOwnPropertyDescriptor(process, "platform");
  Object.defineProperty(process, "platform", { value: "darwin" });
  try {
    assert.equal(s._describeExit(5), "code 5: screen recording permission was refused");
  } finally {
    Object.defineProperty(process, "platform", realPlatform);
  }
});
