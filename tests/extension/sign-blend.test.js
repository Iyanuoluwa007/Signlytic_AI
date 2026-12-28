// How one sign is joined to the next, checked on the real bundled signs.
//
// Each sign was captured on its own, starting and ending with the hands at
// rest. Played back to back, the avatar dropped its hands between signs and
// then jumped: the wrist moved a median 1.18 shoulder-widths in the single
// frame between two signs, against 0.04 per frame inside a sign. SignBlend
// (in avatar3d.js) trims the rest where signs meet and moves into the next
// sign along a minimum-jerk path.
//
// Run with: node --test tests/extension/sign-blend.test.js

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const EXT = path.join(__dirname, "..", "..", "signlytic-extension");
const AVATAR = fs.readFileSync(path.join(EXT, "overlay", "avatar3d.js"), "utf8").replace(/^\uFEFF/, "");

function load() {
  const sandbox = {
    console, setTimeout, clearTimeout,
    THREE: new Proxy({}, { get: () => class { set() { return this; } } }),
  };
  sandbox.window = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(AVATAR, sandbox);
  return sandbox;
}

const SIGNS_DIR = path.join(EXT, "data", "signs", "core");
function signFrames(name) {
  const d = JSON.parse(fs.readFileSync(path.join(SIGNS_DIR, name + ".json"), "utf8"));
  return Array.isArray(d) ? d : d.frames;
}
const ALL = fs.readdirSync(SIGNS_DIR).map((f) => f.replace(/\.json$/, ""));

const sw = (b) => Math.hypot(b[11][0] - b[12][0], b[11][1] - b[12][1]);
function wristStep(a, b) {
  const s = (sw(a.body) + sw(b.body)) / 2;
  return Math.max(...[15, 16].map((k) =>
    Math.hypot(a.body[k][0] - b.body[k][0], a.body[k][1] - b.body[k][1]) / s));
}

test("the move between two signs has no jump", () => {
  const { SignBlend } = load();
  let worst = 0, joins = 0;
  for (let i = 0; i < ALL.length; i += 3) {
    const a = SignBlend.trim(signFrames(ALL[i]), { first: true }).filter(Boolean);
    const b = SignBlend.trim(signFrames(ALL[(i * 7 + 5) % ALL.length]), { last: true }).filter(Boolean);
    if (!a.length || !b.length) continue;
    const seq = [a[a.length - 1], ...SignBlend.between(a[a.length - 1], b[0]), b[0]];
    for (let j = 1; j < seq.length; j++) worst = Math.max(worst, wristStep(seq[j - 1], seq[j]));
    joins++;
  }
  assert.ok(joins > 40, "too few joins tested");
  assert.ok(worst < 0.5, `a transition frame jumped ${worst.toFixed(2)} shoulder-widths`);
});

test("the move eases in and out, and its length grows with the distance", () => {
  const { SignBlend } = load();
  assert.equal(SignBlend.ease(0), 0);
  assert.equal(SignBlend.ease(1), 1);
  assert.ok(SignBlend.ease(0.1) < 0.1 && SignBlend.ease(0.9) > 0.9, "not eased");
  const work = signFrames("WORK").filter(Boolean);
  const near = SignBlend.count(work[10], work[11]);
  const far = SignBlend.count(work[0], signFrames("AFTERNOON").filter(Boolean)[30]);
  assert.ok(near >= 4 && far >= near && far <= 14);
});

test("rest is trimmed only where signs meet", () => {
  const { SignBlend } = load();
  const frames = signFrames("WORK");
  const alone = SignBlend.trim(frames, { first: true, last: true });
  assert.equal(alone.length, frames.length, "a sign on its own lost frames");
  const middle = SignBlend.trim(frames, {});
  assert.ok(middle.length < frames.length, "nothing was trimmed between signs");
  assert.ok(middle.length >= Math.ceil(frames.length * 0.2), "trimmed too much");
});

test("a spelled word (no pose data) is played as it is", () => {
  const { SignBlend } = load();
  const spelled = Array(20).fill(null);
  const last = signFrames("WORK").filter(Boolean).pop();
  assert.deepEqual(SignBlend.framesFor(spelled, last, {}), spelled);
});

test("a hand only one sign has is carried with its wrist, never left behind", () => {
  const { SignBlend } = load();
  const a = signFrames("WORK").filter(Boolean).find((f) => f.rh);
  const b = { ...signFrames("AFTERNOON").filter(Boolean)[20], rh: null };
  for (const f of SignBlend.between(a, b)) {
    if (!f.rh) continue;
    const dx = f.rh[0][0] - f.body[16][0], dy = f.rh[0][1] - f.body[16][1];
    const ax = a.rh[0][0] - a.body[16][0], ay = a.rh[0][1] - a.body[16][1];
    assert.ok(Math.hypot(dx - ax, dy - ay) < 1e-9, "the hand drifted from its wrist");
  }
});

test("the 3D avatar plays the move between signs", () => {
  const sandbox = load();
  const avatar = new sandbox.ThreeAvatarRenderer({}, {});
  avatar.ready = true;
  const drawn = [];
  avatar.applyFrame = (f) => { if (f) drawn.push(f); };
  avatar.resetPose = () => {};
  avatar._showLetters = () => {};
  avatar._scheduleNextFrame = () => {};
  const a = signFrames("WORK"), b = signFrames("AFTERNOON");
  avatar.playQueue([{ gloss: "WORK", frames: a }, { gloss: "AFTERNOON", frames: b }], () => {}, () => {});
  for (let i = 0; i < 400 && avatar.playing; i++) avatar._tick();
  let worst = 0;
  for (let i = 1; i < drawn.length; i++) {
    if (drawn[i - 1].body && drawn[i].body) worst = Math.max(worst, wristStep(drawn[i - 1], drawn[i]));
  }
  // The capture itself has a few fast frames inside signs; the join must not add one.
  const inside = (f) => { let w = 0; const g = f.filter(Boolean); for (let i = 1; i < g.length; i++) w = Math.max(w, wristStep(g[i - 1], g[i])); return w; };
  assert.ok(worst <= Math.max(inside(a), inside(b), 0.5) + 1e-9, `a frame jumped ${worst.toFixed(2)}`);
});

// The hand tracker loses a raised hand in about a quarter of frames, mostly
// for 2 or 3 frames. Short gaps with the hand seen either side are filled.
function hideHand(frames, side, from, len) {
  return frames.map((f, k) => (k >= from && k < from + len ? { ...f, [side]: null } : f));
}

test("a short gap in a hand is filled close to what the tracker saw", () => {
  const { SignBlend } = load();
  let tested = 0, worse = 0;
  for (const name of ALL) {
    const frames = signFrames(name).filter(Boolean);
    const at = frames.findIndex((f, k) => k > 0 && [0, 1, 2, 3, 4, 5].every((d) => frames[k - 1 + d] && frames[k - 1 + d].rh));
    if (at < 1) continue;
    const filled = SignBlend.fillHandGaps(hideHand(frames, "rh", at, 4));
    for (let k = at; k < at + 4; k++) {
      assert.ok(filled[k].rh, `${name}: frame ${k} was not filled`);
      const s = sw(frames[k].body);
      const fillErr = Math.hypot(filled[k].rh[0][0] - frames[k].rh[0][0], filled[k].rh[0][1] - frames[k].rh[0][1]) / s;
      const holdErr = Math.hypot(frames[at - 1].rh[0][0] - frames[k].rh[0][0], frames[at - 1].rh[0][1] - frames[k].rh[0][1]) / s;
      if (fillErr > holdErr + 0.05) worse++;
      tested++;
    }
  }
  assert.ok(tested > 100, "too few gaps tested");
  assert.ok(worse / tested < 0.1, `filling was worse than holding in ${worse} of ${tested} frames`);
});

test("a long gap, or one with the hand missing on one side, is left alone", () => {
  const { SignBlend } = load();
  const frames = signFrames("WORK").filter(Boolean);
  const at = frames.findIndex((f) => f.rh);
  const long = SignBlend.fillHandGaps(hideHand(frames, "rh", at + 1, 30));
  assert.equal(long[at + 10].rh, null, "a 30-frame gap was filled");
  const open = SignBlend.fillHandGaps(hideHand(frames, "rh", 0, at + 2));
  assert.equal(open[0].rh, null, "a gap at the start was filled");
});

test("filling never changes the frames passed in", () => {
  const { SignBlend } = load();
  const frames = signFrames("WORK").filter(Boolean);
  const at = frames.findIndex((f, k) => k > 0 && f.rh && frames[k + 3] && frames[k + 3].rh);
  const holed = hideHand(frames, "rh", at + 1, 2);
  const copy = JSON.stringify(holed);
  SignBlend.fillHandGaps(holed);
  assert.equal(JSON.stringify(holed), copy);
});
