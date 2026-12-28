// overlay/avatar3d.js ÔÇö Signlytic AI Extension ÔÇö 3D Avatar Renderer
// Depends on THREE (r128) and THREE.GLTFLoader loaded before this script.
//
// Bone prefix:
//   Male avatar   ÔåÆ  mixamorig9:
//   Female avatar ÔåÆ  mixamorig8:
//
// Pipeline per frame:
//   MediaPipe Holistic landmarks ÔåÆ compute limb vectors ÔåÆ
//   convert to bone-local quaternions ÔåÆ apply to skeleton bones

// ÔöÇÔöÇÔöÇ CDN / GitHub paths ÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇ
// Served through the Signlytic API rather than as public release assets. The
// avatar models are Mixamo characters and are not licensed for
// redistribution, so they are not offered as standalone downloads; the API
// keeps them in a private store and streams them to the app.
// Bump whenever the model files themselves change. Two caches would otherwise
// pin the old model indefinitely: the GLB is stored in IndexedDB with no expiry
// and checked before the network, and the endpoint serves it with
// "immutable, max-age=31536000". Without a new key and a new URL, anyone who
// already loaded a model would keep it for a year.
const AVATAR_VERSION = '2';

const AVATAR_CDN = {
  male:   `https://signlytic-ai-website.vercel.app/api/avatar/male?v=${AVATAR_VERSION}`,
  female: `https://signlytic-ai-website.vercel.app/api/avatar/female?v=${AVATAR_VERSION}`,
};

// Mixamo exports do not agree on a prefix. The male rig here uses
// "mixamorigHips" and the female "mixamorig8Hips". A hardcoded "mixamorig"
// still matched the female names, but stripping it left "8LeftArm", which
// equals no entry in BONE_NAMES, so not one bone was mapped. The avatar
// loaded, reported itself ready, and then stood still through every sign.
// Read the prefix off the rig rather than assuming it.
function detectBonePrefix(root) {
  let prefix = null;
  root.traverse(o => {
    if (prefix !== null || !o.name) return;
    const m = /^(.*?)Hips$/.exec(o.name);
    if (m) prefix = m[1];
  });
  return prefix;
}

// Depth scaling for body landmarks.
// BSL is signed in the space in front of the chest, so this is what lets the
// hands come forward instead of collapsing onto the torso plane. 0 reproduces
// the old flat behaviour, where hands could only reach the chest by
// intersecting it.
// Scale 2.0 is the physically consistent value (MediaPipe z is roughly the
// scale of its raw x, and raw x is doubled by the x * 2 - 1 mapping below),
// but it drives the forearm to ~0.97 along the view axis, which foreshortens
// the arm into a stub for a head-on camera. 0.75 keeps the hands clearly in
// front of the chest while the forearm stays readable.
const BODY_Z_SCALE = 0.75;

// Solve the wrist to a position rather than pointing the bones along a
// direction. Direction-only retargeting takes limb LENGTH from the rig, so the
// wrist lands at shoulder + rigArmLength * direction and can only reach where
// the avatar's proportions allow. In BSL the location of the hand carries
// meaning, a sign at the chin is not the same sign at the chest, so the wrist
// has to arrive where the capture puts it.
const ARM_IK = true;

// The capture is not in metric units. Its torso measures 1.79 shoulder-widths
// where an adult, and this rig, measure about 1.34, so vertical offsets are
// stretched by roughly half as much again. Mapping through TORSO fractions
// rather than raw shoulder-widths removes that, and needs no magic number:
// the ratio is measured from the rig and from each frame.
//
// Depth gets an explicit gain because MediaPipe's z from a single camera is
// only loosely scaled. 0.22 puts the wrist a median 0.7 shoulder-widths in
// front of the chest, which is where the previous direction-driven code landed
// and is anatomically sensible for signing space.
const IK_Z_GAIN = 0.22;

// Hand landmarks are image-normalised: x is a fraction of the frame WIDTH and
// y of its HEIGHT, so on these 4:3 captures a vertical step reads a third too
// long, and depth comes out compressed. Both gains were fit from the hands
// themselves: each finger bone has one true length, and these are the scalings
// under which those lengths vary least across 34,000 captured hands. Read
// unscaled, a finger pointing at the camera came out pointing up the screen.
const HAND_Y_GAIN = 0.75;
const HAND_Z_GAIN = 2.2;

// How far each finger joint may move from the rig's rest pose, in degrees.
// flex is toward the palm, negative is bending back; abd is sideways. Index 0
// is the knuckle (or the thumb's base), 1 and 2 the joints beyond it. Without
// these a finger could fold back through the hand or bend sideways at a joint
// that only hinges, which is what made a hand look mangled. soft, where
// given, is a band in degrees above the lower limit over which the joint eases
// in rather than stopping hard.
const FINGER_LIMITS = {
  finger: [
    { flex: [-20,  95], abd: 25, spreadFalls: true },
    { flex: [  0, 115], abd:  8, soft: 10 },
    { flex: [ -5,  95], abd:  8, soft: 10 },
  ],
  thumb: [
    { flex: [-50,  70], abd: 60 },
    { flex: [-20,  80], abd: 20 },
    { flex: [-20,  95], abd: 15 },
  ],
};

// The joint nearest the fingertip follows the middle joint at about two thirds
// of its bend. Its own landmark direction is the noisiest on the hand, since
// the last two landmarks of a finger are only a few pixels apart in the source
// video, so it mostly follows that coupling and takes only a share of its own
// reading. Weighted toward the measurement, a noisy tip hooked on its own and
// made a curled hand look like a claw.
const DIP_COUPLING = 0.67;
const DIP_MEASURED_WEIGHT = 0.3;

// Fingers draw together as they curl, as in a fist. The capture's sideways
// angle at each knuckle is blended toward lining the finger up with the middle
// finger, fully so once the knuckle bend plus the middle joint's bend reaches
// this much. The whole finger's curl decides it, not the knuckle alone: a
// finger curling toward the camera reads its sideways angle from depth, the
// least reliable thing the capture measures. Left to the capture, the
// fingers fanned wider the more they curled (a median 12 degrees between index
// and little finger when open, 27 when closed), the opposite of a real hand,
// and spread and curled together read as a claw.
const SPREAD_CURL_FALLOFF = 70;

// Turning the palm over happens along the forearm in a real arm, not at the
// wrist, and this rig has no forearm twist bone, so left alone every degree of
// it lands on the wrist and wrings the mesh there. With the palm matched, the
// hand turns a median 76 degrees about the forearm, 155 at the 90th
// percentile. The forearm takes this share of that, rolling about its own
// axis, which moves nothing: the hand stays exactly where the arm solve put it.
const FOREARM_TWIST_SHARE = 0.5;
const FOREARM_MAX_TWIST = 110;

// A real hand turns at most about 40 degrees in one frame at 25 fps. The
// capture occasionally reads a palm back to front for a single frame (0.46%
// of frames, measured), and following that would flip the avatar's hand over
// and back. Capping the turn per frame leaves real rotations alone and
// reduces those to a twitch. The forearm's share is capped to match.
const HAND_MAX_TURN = 40;

// Finger joints are smoothed with a speed-adaptive filter (the "one euro"
// filter): heavy smoothing while a finger is nearly still, which is where the
// capture's tremor shows, and little while it moves fast, so deliberate
// handshape changes are not dragged. Unfiltered, about a fifth of the
// capture's finger joint movements reverse direction from one frame to the
// next and the largest jump 66 degrees in 1/25 s, which no finger does.
// Cutoff in Hz at rest, and how much it rises per degree per second of speed.
const FINGER_MIN_CUTOFF = 1.6;
const FINGER_BETA = 0.006;
// No finger joint moves further than this in one frame, about 750 degrees a
// second, which is quicker than fingerspelling needs and slower than a
// tracking glitch.
const FINGER_MAX_STEP = 30;

// A hand the capture has lost holds its shape through a short dropout (half of
// all gaps are one or two frames, mid-sign), then relaxes. About a third of
// frames have no data for either hand, usually because it is resting below
// the frame, and a hand frozen in its last handshape there, or held in the
// rig's dead-straight T-pose fingers, looks like a mannequin's.
const HAND_HOLD_FRAMES = 4;
const HAND_RELAX_RATE = 0.15;      // share of the way to relaxed, per frame
// A relaxed hand: wrist straight, fingers gently curled, a little more toward
// the little finger. Degrees of bend at the knuckle, middle and end joints.
const RELAXED_FLEX = {
  Thumb:  [ 5, 10, 15],
  Index:  [18, 28, 12],
  Middle: [22, 32, 14],
  Ring:   [26, 36, 16],
  Pinky:  [30, 40, 18],
};
// The rig's T-pose holds the thumb splayed well away from the index; a
// resting thumb lies close alongside it. Degrees drawn in at the thumb's base.
const RELAXED_THUMB_IN = 30;

// The capture's body is not the avatar's. A resting hand the capture puts at
// the signer's hip can land inside the avatar's wider waist, leaving only the
// fingertips poking through the shirt: the wrist or the fingertips were inside
// the body in 12% of hand-frames on the male avatar and 5.8% on the female.
// The torso's width and depth are measured from the mesh at load, slice by
// slice from the shoulders to just below the hips, and a wrist target inside
// that is pushed back out to clear
// the surface by this much, in shoulder-widths, so a hand can rest on the
// body, as many signs need, but not sink into it. Each slice is treated as a
// rounded rectangle (|x/a|^4 + |z/b|^4 = 1), which a waist is much closer to
// than an ellipse; an ellipse left the corners at the sides and back thin
// enough for a hand to pass through. The middle of the hand is tested as well
// as the wrist, since a wrist just clear of the body can still point the
// fingers into it.
const TORSO_STEPS = 12;     // slices per torso length
const TORSO_SLICES = 14;    // how many, so the last sits 1.17 torso lengths down
const TORSO_CLEARANCE = 0.06;

// A wrist bends about 80 degrees each way at most. Twist is left free: it is
// how the palm turns to face up or down, and palm orientation carries meaning.
const WRIST_MAX_SWING = 80;

const FINGER_NAMES = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky'];

// Capture frames are played at this rate, before any speed setting.
const PLAYBACK_FPS = 25;

// One euro filter for one angle, sampled at the playback rate.
class AngleFilter {
  constructor(x) { this.x = x; this.dx = 0; }
  static alpha(cutoff, rate) { return 1 / (1 + rate / (2 * Math.PI * cutoff)); }
  step(x, rate) {
    const dx = (x - this.x) * rate;
    this.dx += AngleFilter.alpha(1.0, rate) * (dx - this.dx);
    const cutoff = FINGER_MIN_CUTOFF + FINGER_BETA * Math.abs(this.dx) * 180 / Math.PI;
    let y = this.x + AngleFilter.alpha(cutoff, rate) * (x - this.x);
    const max = FINGER_MAX_STEP * Math.PI / 180;
    y = this.x + Math.max(-max, Math.min(max, y - this.x));
    this.x = y;
    return y;
  }
  set(x) { this.x = x; this.dx = 0; }
}

// Sideways angle of a joint in the relaxed pose, in radians. Only the thumb's
// base moves: toward the index is positive abduction on the left hand and
// negative on the right, measured on both rigs.
function relaxedAbd(side, f, k) {
  if (f !== 'Thumb' || k !== 0) return 0;
  return (side === 'l' ? 1 : -1) * RELAXED_THUMB_IN * Math.PI / 180;
}

// A palm as an orthonormal frame: across (pinky to index), up (wrist to middle
// knuckle), and their normal. For a LEFT hand the normal points out of the
// back of the hand, for a right hand out of the palm, because mirroring flips
// handedness; palmSide corrects for that so it always points out of the palm.
// Returns null when the points are too close together to define a plane.
function palmBasis(W, I, M, K, side) {
  const up = M.clone().sub(W);
  const across = I.clone().sub(K);
  if (up.lengthSq() < 1e-12 || across.lengthSq() < 1e-12) return null;
  up.normalize(); across.normalize();
  const n = across.clone().cross(up);
  if (n.lengthSq() < 1e-8) return null;
  n.normalize();
  const across2 = up.clone().cross(n).normalize();
  return {
    m: new THREE.Matrix4().makeBasis(across2, up, n),
    palmSide: side === 'l' ? n.clone().negate() : n.clone(),
  };
}

// ─── Pose normalisation ──────────────────────────────────────────────────────
// Raw sign capture data is unreliable: across a 250-sign sample, 62% of signs
// never lift the wrist above the shoulder and 27% of frames place it below the
// bottom of the source video (y > 1). Consumed raw, the arms hang at hip height.
// This repairs each frame before it drives anything: re-anchor on the shoulder
// midpoint, rescale by shoulder width, clamp the extremities back into signing
// space, fill dropouts from the previous frame, and smooth temporally.
// Stateful across frames, so each consumer owns its own instance.
const POSE_NORM = {
  HAND_SMOOTH:     0.4,   // 0 = no smoothing, 1 = frozen
  BODY_EXT_SMOOTH: 0.6,   // smoothing for body landmarks 15-22 (wrists/fingers)
  BODY_EXT_START:  15,    // first extremity landmark index
  BODY_EXT_END:    22,    // last extremity landmark index
  TARGET_W:        0.18,  // shoulder width is normalised to this
  TARGET_X:        0.5,
  TARGET_Y:        0.35,
  MAX_EXT_DIST:    0.35,  // max extremity distance from the shoulder midpoint

  // The capture runs two trackers, one for the body and one for the hands,
  // and they do not always agree. Across 1,301 signs the hand tracker's wrist
  // was more than 0.3 shoulder-widths from the body's wrist in 13% of
  // hand-frames. Two different faults hide in that, told apart by the elbows:
  //
  // The hand tracker labelled the hands the wrong way round. In 68% of those
  // frames the hand sits one forearm's length from the OTHER elbow, and its
  // fingers curl away from the palm under its label (30% curl toward it,
  // against 94% where the trackers agree), which a mislabelled hand does.
  // NO and YES are like that in every frame. Such a hand is re-labelled, so
  // its fingers drive the right hand and its palm faces the right way.
  //
  // Or the body tracker lost the wrist, typically a hand low in the frame.
  // Then the body's wrist is moved onto the hand tracker's, which is the
  // dedicated model, easing there and back so nothing snaps when a hand
  // appears or is lost. Without this the 3D arm followed the body's wrist
  // while the 2D drew the hand somewhere else, detached from its own arm.
  //
  // Together: wrist and hand more than 0.3 apart in 14.6% of hand-frames
  // before, 2.2% after; fingers curling toward the palm 87.4% before, 91.6%
  // after, which is the independent check that the re-labelling is right.
  FOREARM:         0.68,  // shoulder-widths, median where the trackers agree
  HAND_DISPUTE:    0.3,   // hand wrist this far from the body wrist is disputed
  SWAP_MARGIN:     0.1,   // the other elbow must fit better by this much
  SWAP_CURL_VETO:  0.2,   // never re-label a hand that already curls toward its palm
  WRIST_FOLLOW:    0.4,   // share of the way to the hand's wrist, per frame
  // A one-frame verdict is noise: 62% of re-labelled stretches lasted a single
  // frame, which would swap the hands back and forth. The labelling changes
  // only after this many frames in a row agree.
  SWAP_HOLD:       3,
};

// ── Sign-to-sign blending ────────────────────────────────────────────────────
// Each sign was captured on its own: it starts and ends with the hands at
// rest, and nothing joins one sign to the next. Measured over the 192 bundled
// signs, the wrist moved a median 0.04 shoulder-widths per frame inside a
// sign but jumped a median 1.18 in the single frame between two signs, so the
// avatar dropped its hands and then teleported. SignBlend trims the rest
// frames where signs meet and moves the body from the last frame shown into
// the next sign along a minimum-jerk path, the speed profile of a human reach.
// It works on landmark frames, so the 2D and 3D renderers share it.
const SIGN_BLEND = {
  // A wrist counts as at rest below this share of the way from shoulders to hips
  REST_DEPTH:     0.75,
  KEEP_REST:      2,     // rest frames kept next to the movement
  MAX_TRIM:       0.4,   // never trim more than this share of a sign per end
  // Minimum-jerk peak speed is 1.875 times the average. Frames are chosen so
  // the peak stays at or under MAX_STEP shoulder-widths per frame, about the
  // speed of a fast movement inside a sign.
  MAX_STEP:       0.25,
  MIN_FRAMES:     4,
  MAX_FRAMES:     14,
  // The hand tracker loses a raised hand in about a quarter of frames, mostly
  // for 2 or 3 frames. A gap up to this long, with the hand seen on both
  // sides, is filled in rather than held and then relaxed.
  MAX_HAND_GAP:   12,
};

const SignBlend = {
  // Minimum-jerk position profile, 0..1
  ease(t) { return t * t * t * (10 + t * (-15 + 6 * t)); },

  _shoulderWidth(body) {
    const a = body[11], b = body[12];
    return Math.hypot(a[0] - b[0], a[1] - b[1]) || 1e-6;
  },

  _atRest(frame) {
    const b = frame && frame.body;
    if (!b || !b[23] || !b[24]) return false;
    const sy = (b[11][1] + b[12][1]) / 2;
    const hy = (b[23][1] + b[24][1]) / 2;
    return Math.min(b[15][1], b[16][1]) > sy + SIGN_BLEND.REST_DEPTH * (hy - sy);
  },

  // The frames of a sign worth playing when it is joined to others: leading
  // rest is dropped unless it is the first sign, trailing rest unless it is
  // the last. Null frames (fingerspelling) are left alone.
  trim(frames, { first = false, last = false } = {}) {
    if (!frames || !frames.some(Boolean)) return frames || [];
    const n = frames.length;
    const cap = Math.floor(n * SIGN_BLEND.MAX_TRIM);
    let start = 0, end = n;
    if (!first) {
      let i = 0;
      while (i < n && (!frames[i] || this._atRest(frames[i]))) i++;
      if (i < n) start = Math.min(cap, Math.max(0, i - SIGN_BLEND.KEEP_REST));
    }
    if (!last) {
      let j = n - 1;
      while (j >= start && (!frames[j] || this._atRest(frames[j]))) j--;
      if (j >= start) end = Math.max(n - cap, Math.min(n, j + 1 + SIGN_BLEND.KEEP_REST));
    }
    return end - start >= 2 ? frames.slice(start, end) : frames;
  },

  // How many frames the move from frame a to frame b needs
  count(a, b) {
    const s = (this._shoulderWidth(a.body) + this._shoulderWidth(b.body)) / 2;
    let d = 0;
    for (const k of [15, 16]) {
      d = Math.max(d, Math.hypot(a.body[k][0] - b.body[k][0], a.body[k][1] - b.body[k][1]) / s);
    }
    const n = Math.ceil(1.875 * d / SIGN_BLEND.MAX_STEP);
    return Math.max(SIGN_BLEND.MIN_FRAMES, Math.min(SIGN_BLEND.MAX_FRAMES, n));
  },

  _lerpPts(p, q, t) {
    return p.map((v, i) => {
      const w = q[i] || v;
      return [v[0] + (w[0] - v[0]) * t, v[1] + (w[1] - v[1]) * t, (v[2] || 0) + ((w[2] || 0) - (v[2] || 0)) * t];
    });
  },

  // A hand carried along with its body wrist, keeping its shape
  _carry(hand, fromWrist, toWrist) {
    const dx = toWrist[0] - fromWrist[0], dy = toWrist[1] - fromWrist[1], dz = (toWrist[2] || 0) - (fromWrist[2] || 0);
    return hand.map((v) => [v[0] + dx, v[1] + dy, (v[2] || 0) + dz]);
  },

  _blendHand(ha, hb, t, body, a, b, wristIdx) {
    if (ha && hb) {
      // Shape and position separately, so the hand does not shrink mid-way
      const wa = ha[0], wb = hb[0];
      const w = [wa[0] + (wb[0] - wa[0]) * t, wa[1] + (wb[1] - wa[1]) * t, (wa[2] || 0) + ((wb[2] || 0) - (wa[2] || 0)) * t];
      const ra = ha.map((v) => [v[0] - wa[0], v[1] - wa[1], (v[2] || 0) - (wa[2] || 0)]);
      const rb = hb.map((v) => [v[0] - wb[0], v[1] - wb[1], (v[2] || 0) - (wb[2] || 0)]);
      return this._lerpPts(ra, rb, t).map((v) => [v[0] + w[0], v[1] + w[1], v[2] + w[2]]);
    }
    // Only one side has the hand: carry it with its wrist for half the move,
    // then let the renderer relax it as it does for any missing hand.
    if (ha && t < 0.5) return this._carry(ha, a.body[wristIdx], body[wristIdx]);
    if (hb && t >= 0.5) return this._carry(hb, b.body[wristIdx], body[wristIdx]);
    return null;
  },

  // Fills short gaps in each hand: the shape is blended between the frames
  // either side of the gap, and placed on that frame's body wrist with the
  // hand-to-wrist offset blended the same way. Returns a new array; frames
  // without gaps are passed through as they are.
  fillHandGaps(frames) {
    if (!frames || frames.length < 3) return frames;
    let out = null;
    for (const [side, wristIdx] of [['lh', 15], ['rh', 16]]) {
      let i = 0;
      while (i < frames.length) {
        const f = frames[i];
        if (!f || f[side] || !f.body) { i++; continue; }
        // A gap starts at i: find where it ends and the frames around it
        let j = i;
        while (j < frames.length && frames[j] && frames[j].body && !frames[j][side]) j++;
        const before = frames[i - 1], after = frames[j];
        const len = j - i;
        if (before && before[side] && before.body && after && after[side] && after.body && len <= SIGN_BLEND.MAX_HAND_GAP) {
          if (!out) out = frames.slice();
          const ha = before[side], hb = after[side];
          const offA = [ha[0][0] - before.body[wristIdx][0], ha[0][1] - before.body[wristIdx][1], (ha[0][2] || 0) - (before.body[wristIdx][2] || 0)];
          const offB = [hb[0][0] - after.body[wristIdx][0], hb[0][1] - after.body[wristIdx][1], (hb[0][2] || 0) - (after.body[wristIdx][2] || 0)];
          const relA = ha.map((v) => [v[0] - ha[0][0], v[1] - ha[0][1], (v[2] || 0) - (ha[0][2] || 0)]);
          const relB = hb.map((v) => [v[0] - hb[0][0], v[1] - hb[0][1], (v[2] || 0) - (hb[0][2] || 0)]);
          for (let k = i; k < j; k++) {
            const t = (k - i + 1) / (len + 1);
            const w = out[k].body[wristIdx];
            const base = [w[0] + offA[0] + (offB[0] - offA[0]) * t, w[1] + offA[1] + (offB[1] - offA[1]) * t, (w[2] || 0) + offA[2] + (offB[2] - offA[2]) * t];
            const hand = this._lerpPts(relA, relB, t).map((v) => [v[0] + base[0], v[1] + base[1], v[2] + base[2]]);
            out[k] = Object.assign({}, out[k], { [side]: hand });
          }
        }
        i = Math.max(j, i + 1);
      }
    }
    return out || frames;
  },

  // Frames strictly between a and b
  between(a, b) {
    if (!a || !b || !a.body || !b.body) return [];
    const n = this.count(a, b);
    const out = [];
    for (let i = 1; i <= n; i++) {
      const t = this.ease(i / (n + 1));
      const body = this._lerpPts(a.body, b.body, t);
      out.push({
        body,
        lh: this._blendHand(a.lh, b.lh, t, body, a, b, 15),
        rh: this._blendHand(a.rh, b.rh, t, body, a, b, 16),
      });
    }
    return out;
  },

  // What to play for one sign: the move from the last frame shown, then the
  // sign with its rest trimmed. Signs with no pose data are played as they
  // are (they are spelled), and the move waits for the next real sign.
  framesFor(frames, lastShown, { first = false, last = false } = {}) {
    if (!frames || !frames.some(Boolean)) return frames || [];
    const kept = this.trim(this.fillHandGaps(frames), { first: first || !lastShown, last });
    const target = kept.find(Boolean);
    return lastShown ? this.between(lastShown, target).concat(kept) : kept;
  },
};

class PoseNormaliser {
  constructor() {
    this.reset();
  }

  reset() {
    this.prevBody = null;
    this.prevLH   = null;
    this.prevRH   = null;
    this.wristShift = { l: [0, 0], r: [0, 0] };
    this.swapped = false;
    this.swapVotes = 0;
  }

  // Do the hand tracker's two hands belong the other way round? Decided on
  // normalised landmarks, where a shoulder width is POSE_NORM.TARGET_W.
  // lh belongs with body landmarks 13 (elbow) and 15 (wrist), rh with 14, 16.
  _handsSwapped(body, lh, rh) {
    const P = POSE_NORM;
    if (!body || !body[11] || !body[12]) return false;
    const sw = Math.hypot(body[11][0] - body[12][0], body[11][1] - body[12][1]);
    if (!(sw > 1e-6)) return false;
    const has = (h) => h && h.length >= 21 && h[0];
    const dist = (a, b) => (a && b) ? Math.hypot(a[0] - b[0], a[1] - b[1]) / sw : Infinity;
    // how badly a hand fits an arm: its wrist against one forearm from the elbow
    const fit = (h, elbow) => body[elbow] ? Math.abs(dist(h[0], body[elbow]) - P.FOREARM) : Infinity;
    // do the fingers curl toward the palm, for a hand of this label?
    const curls = (h, isLeftLabel) => {
      const ok = [0, 5, 9, 17, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20, 13].every(i => h[i]);
      if (!ok) return 0;
      const v = (i) => [-h[i][0], -h[i][1] * HAND_Y_GAIN, -(h[i][2] || 0) * HAND_Z_GAIN];
      const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
      const unit = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
      const up = unit(sub(v(9), v(0))), across = unit(sub(v(5), v(17)));
      let n = unit([across[1] * up[2] - across[2] * up[1], across[2] * up[0] - across[0] * up[2], across[0] * up[1] - across[1] * up[0]]);
      if (!isLeftLabel) n = n.map(x => -x);   // rh drives the rig's left hand
      let c = 0;
      for (const [m, t] of [[5, 8], [9, 12], [13, 16], [17, 20]]) {
        const d = unit(sub(v(t), v(m)));
        c += (d[0] * n[0] + d[1] * n[1] + d[2] * n[2]) / 4;
      }
      return c;
    };
    if (has(lh) && has(rh)) {
      const disputed = Math.max(dist(lh[0], body[15]), dist(rh[0], body[16])) > P.HAND_DISPUTE;
      if (!disputed) return false;
      const asLabelled = fit(lh, 13) + fit(rh, 14), swapped = fit(lh, 14) + fit(rh, 13);
      return swapped < asLabelled - P.SWAP_MARGIN && curls(lh, true) + curls(rh, false) < 2 * P.SWAP_CURL_VETO;
    }
    for (const [h, own, ownElbow, otherElbow, isLeft] of [[lh, 15, 13, 14, true], [rh, 16, 14, 13, false]]) {
      if (!has(h)) continue;
      if (dist(h[0], body[own]) <= P.HAND_DISPUTE) return false;
      return fit(h, otherElbow) < fit(h, ownElbow) - P.SWAP_MARGIN && curls(h, isLeft) < P.SWAP_CURL_VETO;
    }
    return false;
  }

  normalise(frame) {
    if (!frame || !frame.body) return frame;
    const body = frame.body;
    const lShoulder = body[11];
    const rShoulder = body[12];
    if (!lShoulder || !rShoulder) return frame;

    const anchorX = (lShoulder[0] + rShoulder[0]) / 2;
    const anchorY = (lShoulder[1] + rShoulder[1]) / 2;

    const shoulderW = Math.abs(lShoulder[0] - rShoulder[0]);
    if (shoulderW < 0.01) return frame;
    const scale = POSE_NORM.TARGET_W / shoulderW;

    // Z is scaled by the same factor as X/Y. The 2D renderer ignores Z, but the
    // avatar drives depth from it, and leaving it unscaled would make the depth
    // of a sign depend on how far the signer stood from the camera.
    const normLms = (lms) => {
      if (!lms) return null;
      return lms.map(lm => lm ? [
        POSE_NORM.TARGET_X + (lm[0] - anchorX) * scale,
        POSE_NORM.TARGET_Y + (lm[1] - anchorY) * scale,
        (lm[2] || 0) * scale,
      ] : lm);
    };

    // Pull outlier finger landmarks back toward the hand centroid
    const clampHand = (lms) => {
      if (!lms || lms.length < 5) return lms;
      const anchors = [0, 5, 9, 13, 17].map(i => lms[i]).filter(Boolean);
      if (anchors.length < 3) return lms;
      const cx = anchors.reduce((s, p) => s + p[0], 0) / anchors.length;
      const cy = anchors.reduce((s, p) => s + p[1], 0) / anchors.length;
      const avgR = anchors.reduce((s, p) => s + Math.hypot(p[0] - cx, p[1] - cy), 0) / anchors.length;
      const maxR = Math.max(avgR * 2.5, 0.02);
      return lms.map(lm => {
        if (!lm) return lm;
        const d = Math.hypot(lm[0] - cx, lm[1] - cy);
        if (d > maxR) {
          const ratio = maxR / d;
          return [cx + (lm[0] - cx) * ratio, cy + (lm[1] - cy) * ratio, lm[2] || 0];
        }
        return lm;
      });
    };

    const smoothHand = (cur, prev) => {
      if (!cur || !prev || prev.length !== cur.length) return cur;
      const a = POSE_NORM.HAND_SMOOTH;
      return cur.map((lm, i) => (lm && prev[i]) ? [
        lm[0] * (1 - a) + prev[i][0] * a,
        lm[1] * (1 - a) + prev[i][1] * a,
        (lm[2] || 0) * (1 - a) + (prev[i][2] || 0) * a,
      ] : lm);
    };

    let normBody = normLms(frame.body);
    let rawLH = normLms(frame.lh), rawRH = normLms(frame.rh);
    const want = this._handsSwapped(normBody, rawLH, rawRH);
    if (want === this.swapped) this.swapVotes = 0;
    else if (++this.swapVotes >= POSE_NORM.SWAP_HOLD) { this.swapped = want; this.swapVotes = 0; }
    if (this.swapped) [rawLH, rawRH] = [rawRH, rawLH];
    let normLH   = smoothHand(clampHand(rawLH), this.prevLH);
    let normRH   = smoothHand(clampHand(rawRH), this.prevRH);
    this.prevLH = normLH;
    this.prevRH = normRH;

    const S = POSE_NORM.BODY_EXT_START;
    const E = POSE_NORM.BODY_EXT_END;

    // Fill dropped extremity points from the previous frame
    if (normBody && this.prevBody) {
      for (let i = S; i <= E && i < normBody.length; i++) {
        if (!normBody[i] && this.prevBody[i]) normBody[i] = this.prevBody[i].slice();
      }
    }
    if (normLH && this.prevLH) {
      normLH = normLH.map((lm, i) => (!lm && this.prevLH[i]) ? this.prevLH[i].slice() : lm);
    }
    if (normRH && this.prevRH) {
      normRH = normRH.map((lm, i) => (!lm && this.prevRH[i]) ? this.prevRH[i].slice() : lm);
    }

    // Clamp extremities into signing space around the torso. This is what pulls
    // off-frame wrists back up in front of the chest.
    if (normBody) {
      const midX = (normBody[11] && normBody[12]) ? (normBody[11][0] + normBody[12][0]) / 2 : POSE_NORM.TARGET_X;
      const midY = (normBody[11] && normBody[12]) ? (normBody[11][1] + normBody[12][1]) / 2 : POSE_NORM.TARGET_Y;
      for (let i = S; i <= E && i < normBody.length; i++) {
        if (!normBody[i]) continue;
        const dx = normBody[i][0] - midX;
        const dy = normBody[i][1] - midY;
        const d = Math.hypot(dx, dy);
        if (d > POSE_NORM.MAX_EXT_DIST) {
          const ratio = POSE_NORM.MAX_EXT_DIST / d;
          normBody[i] = [midX + dx * ratio, midY + dy * ratio, normBody[i][2] || 0];
        }
      }
    }

    // Temporal smoothing on the extremities (wrists/fingers), which is what
    // makes the noisy depth channel usable instead of having to discard it.
    if (normBody && this.prevBody && this.prevBody.length === normBody.length) {
      const a = POSE_NORM.BODY_EXT_SMOOTH;
      for (let i = S; i <= E && i < normBody.length; i++) {
        if (normBody[i] && this.prevBody[i]) {
          normBody[i] = [
            normBody[i][0] * (1 - a) + this.prevBody[i][0] * a,
            normBody[i][1] * (1 - a) + this.prevBody[i][1] * a,
            (normBody[i][2] || 0) * (1 - a) + (this.prevBody[i][2] || 0) * a,
          ];
        }
      }
    }
    this.prevBody = normBody;

    // Move each body wrist, and the body tracker's own hand points with it,
    // onto the hand tracker's wrist, easing toward it while the hand is seen
    // and back once it is lost. Works on a copy, so the smoothing above keeps
    // running on the body tracker's own readings.
    let outBody = normBody;
    if (normBody) {
      outBody = normBody.map(p => p ? p.slice() : p);
      const a = POSE_NORM.WRIST_FOLLOW;
      for (const [key, hand, wrist, pts] of [['l', normLH, 15, [15, 17, 19, 21]], ['r', normRH, 16, [16, 18, 20, 22]]]) {
        const d = this.wristShift[key];
        const tx = (hand && hand[0] && outBody[wrist]) ? hand[0][0] - outBody[wrist][0] : 0;
        const ty = (hand && hand[0] && outBody[wrist]) ? hand[0][1] - outBody[wrist][1] : 0;
        d[0] += (tx - d[0]) * a; d[1] += (ty - d[1]) * a;
        for (const i of pts) if (outBody[i]) outBody[i] = [outBody[i][0] + d[0], outBody[i][1] + d[1], outBody[i][2] || 0];
      }
    }

    return { body: outBody, lh: normLH, rh: normRH };
  }
}

// MediaPipe Holistic body landmark indices (upper body only ÔÇö BSL relevant)
const MP = {
  NOSE:          0,
  L_SHOULDER:   11,  R_SHOULDER:  12,
  L_ELBOW:      13,  R_ELBOW:     14,
  L_WRIST:      15,  R_WRIST:     16,
  L_HIP:        23,  R_HIP:       24,
};

// MediaPipe Hand landmark indices
const MH = {
  WRIST:    0,
  THUMB:    [1,2,3,4],
  INDEX:    [5,6,7,8],
  MIDDLE:   [9,10,11,12],
  RING:     [13,14,15,16],
  PINKY:    [17,18,19,20],
};

// Mixamo upper-body bone names (appended to prefix)
const BONE_NAMES = {
  hips:        'Hips',
  spine:       'Spine',
  spine1:      'Spine1',
  spine2:      'Spine2',
  neck:        'Neck',
  head:        'Head',
  lUpLeg:      'LeftUpLeg',
  rUpLeg:      'RightUpLeg',
  lShoulder:   'LeftShoulder',
  lArm:        'LeftArm',
  lForeArm:    'LeftForeArm',
  lHand:       'LeftHand',
  rShoulder:   'RightShoulder',
  rArm:        'RightArm',
  rForeArm:    'RightForeArm',
  rHand:       'RightHand',
  // Left hand fingers (Index, Middle, Ring, Pinky, Thumb ÔÇö 3 bones each)
  lIndex1: 'LeftHandIndex1', lIndex2: 'LeftHandIndex2', lIndex3: 'LeftHandIndex3',
  lMiddle1:'LeftHandMiddle1',lMiddle2:'LeftHandMiddle2',lMiddle3:'LeftHandMiddle3',
  lRing1:  'LeftHandRing1',  lRing2:  'LeftHandRing2',  lRing3:  'LeftHandRing3',
  lPinky1: 'LeftHandPinky1', lPinky2: 'LeftHandPinky2', lPinky3: 'LeftHandPinky3',
  lThumb1: 'LeftHandThumb1', lThumb2: 'LeftHandThumb2', lThumb3: 'LeftHandThumb3',
  // Right hand fingers
  rIndex1: 'RightHandIndex1', rIndex2: 'RightHandIndex2', rIndex3: 'RightHandIndex3',
  rMiddle1:'RightHandMiddle1',rMiddle2:'RightHandMiddle2',rMiddle3:'RightHandMiddle3',
  rRing1:  'RightHandRing1',  rRing2:  'RightHandRing2',  rRing3:  'RightHandRing3',
  rPinky1: 'RightHandPinky1', rPinky2: 'RightHandPinky2', rPinky3: 'RightHandPinky3',
  rThumb1: 'RightHandThumb1', rThumb2: 'RightHandThumb2', rThumb3: 'RightHandThumb3',
};

// ÔöÇÔöÇÔöÇ IDB helpers for GLB blob caching ÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇ
let _glbDb = null;

async function openGlbDB() {
  if (_glbDb) return _glbDb;
  return new Promise((res, rej) => {
    const req = indexedDB.open('signlytic-glb-cache', 1);
    req.onupgradeneeded = e => e.target.result.createObjectStore('glb', { keyPath: 'key' });
    req.onsuccess = e => { _glbDb = e.target.result; res(_glbDb); };
    req.onerror   = e => rej(e);
  });
}

async function glbCacheGet(key) {
  try {
    const db = await openGlbDB();
    return new Promise(res => {
      const req = db.transaction('glb','readonly').objectStore('glb').get(key);
      req.onsuccess = () => res(req.result?.data || null);
      req.onerror   = () => res(null);
    });
  } catch { return null; }
}

// Removes models cached under an older scheme or version, so bumping the
// version does not simply accumulate copies in the user's browser.
async function glbCacheDeleteLegacy(gender) {
  try {
    const db = await openGlbDB();
    const tx = db.transaction('glb', 'readwrite');
    const store = tx.objectStore('glb');
    store.delete(`glb-${gender}`);
    for (let v = 1; v < Number(AVATAR_VERSION); v++) {
      store.delete(`glb-${gender}-v${v}`);
    }
  } catch {}
}

// Resolves once the copy is gone, or could not be deleted. False if not deleted.
async function glbCacheDelete(key) {
  try {
    const db = await openGlbDB();
    return await new Promise((res) => {
      const tx = db.transaction('glb', 'readwrite');
      tx.objectStore('glb').delete(key);
      tx.oncomplete = () => res(true);
      tx.onerror = tx.onabort = () => res(false);
    });
  } catch { return false; }
}

async function glbCacheSet(key, arrayBuffer) {
  try {
    const db = await openGlbDB();
    const tx  = db.transaction('glb','readwrite');
    tx.objectStore('glb').put({ key, data: arrayBuffer });
  } catch {}
}

// Downloads the model. A download can go quiet without ever failing, which left
// the panel on "loading" for good, so one that has almost stopped is given up
// and tried once more. A second try usually takes under a second.
const STALL_MS    = 10000;        // this long ...
const STALL_BYTES = 128 * 1024;   // ... to bring this much
async function downloadModel(url, onProgress, lastTry = false) {
  const stop = new AbortController();
  let timer;
  const watch = () => { clearTimeout(timer); timer = setTimeout(() => stop.abort(), STALL_MS); };
  watch();
  try {
    const res = await fetch(url, { signal: stop.signal });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);

    const total = parseInt(res.headers.get('content-length') || '0', 10);
    const reader = res.body.getReader();
    const chunks = [];
    let received = 0;
    let counted  = 0;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.length;
      if (received - counted >= STALL_BYTES) { counted = received; watch(); }
      if (onProgress && total) onProgress(received / total);
    }
    return await new Blob(chunks).arrayBuffer();
  } catch (err) {
    if (!stop.signal.aborted || lastTry) throw err;
  } finally {
    clearTimeout(timer);
  }
  return downloadModel(url, onProgress, true);
}

// How long to wait before drawing a player's next frame. Timed from when the last
// frame was due, not from when it was drawn: waiting a full frame after each
// drawing added the drawing time to every frame, and signing ran 20% slow.
// Starts afresh after a pause, or if it has fallen well behind.
function frameDelay(player, fps) {
  const period = 1000 / fps;
  const now = Date.now();
  player._frameDue = (player._frameDue || now) + period;
  if (player._frameDue > now + period || player._frameDue < now - 200) player._frameDue = now + period;
  return Math.max(0, player._frameDue - now);
}

// ÔöÇÔöÇÔöÇ ThreeAvatarRenderer ÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇ
class ThreeAvatarRenderer {
  constructor(canvas, options = {}) {
    this.canvas  = canvas;
    this.gender  = options.gender || 'male';
    this.speed   = options.speed  || 1.0;
    // Optional override for hosts that must serve the GLB same-origin
    // (browser pages cannot fetch GitHub release assets cross-origin)
    this.modelUrl = options.modelUrl || null;
    // Draw on a clear background so the host can sit over other windows.
    // The desktop overlay needs this; the in-page panel does not.
    this.transparent = options.transparent === true;

    // Repairs raw capture data before it drives the skeleton. Per-instance
    // because it carries frame-to-frame state. Pass normalise:false only if
    // the caller has already normalised the frames it supplies.
    this._normaliser = options.normalise === false ? null : new PoseNormaliser();

    // Three.js objects
    this.renderer = null;
    this.scene    = null;
    this.camera   = null;
    this.model    = null;
    this.mixer    = null;
    this.bones    = {};       // key ÔåÆ THREE.Bone
    this.restQ    = {};       // key ÔåÆ THREE.Quaternion (rest pose)
    this.clock    = new THREE.Clock();

    // Sign queue playback
    this._queue   = [];
    this._signIdx = 0;
    this._frameIdx= 0;
    this._rafId   = null;
    this._onGlossChange = null;  // callback(idx)
    this._letters = null;        // sprite spelling a word that has no sign
    this._onDone        = null;  // callback()

    // State
    this.ready    = false;
    this.loading  = false;
  }

  // ÔöÇÔöÇ Init Three.js scene ÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇ
  initScene() {
    const W = this.canvas.parentElement?.clientWidth  || 320;
    const H = this.canvas.parentElement?.clientHeight || 180;

    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: true,
      alpha: true,
    });
    this.renderer.setSize(W, H);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = false;
    this.renderer.outputEncoding = THREE.sRGBEncoding;
    this.renderer.setClearColor(0x06080f, this.transparent ? 0 : 1);

    this.scene = new THREE.Scene();
    if (!this.transparent) {
      this.scene.background = new THREE.Color(0x06080f);
      // Subtle fog for depth. Skipped when transparent: fog blends toward a
      // background colour that is not being drawn, which greys out the avatar.
      this.scene.fog = new THREE.Fog(0x06080f, 8, 20);
    }

    // Camera ÔÇö orthographic-ish perspective, framed on upper body
    this.camera = new THREE.PerspectiveCamera(40, W / H, 0.1, 100);
    this.camera.position.set(0, 1.55, 2.2);
    this.camera.lookAt(0, 1.3, 0);

    // Lighting
    const ambient = new THREE.AmbientLight(0x5eead4, 0.4);
    this.scene.add(ambient);

    const key = new THREE.DirectionalLight(0xffffff, 0.9);
    key.position.set(1.5, 3, 2);
    this.scene.add(key);

    const fill = new THREE.DirectionalLight(0x0e7c6b, 0.35);
    fill.position.set(-2, 1, 1);
    this.scene.add(fill);

    const rim = new THREE.DirectionalLight(0x1e3a5f, 0.5);
    rim.position.set(0, -1, -3);
    this.scene.add(rim);

    // Render loop (runs even without animation ÔÇö keeps scene live)
    const loop = () => {
      this._rafId = requestAnimationFrame(loop);
      const delta = this.clock.getDelta();
      if (!this.canvas.clientWidth) return;   // hidden: nothing to draw
      this._fitToParent();
      if (this.mixer) this.mixer.update(delta);
      this.renderer.render(this.scene, this.camera);
    };
    loop();
  }

  // ÔöÇÔöÇ Load GLB ÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇ
  async load(onProgress) {
    if (this.loading || this.ready) return;
    this.loading = true;

    const url   = this.modelUrl || AVATAR_CDN[this.gender];
    const cacheKey = `glb-${this.gender}-v${AVATAR_VERSION}`;

    // 1. Try IDB cache
    let arrayBuffer = await glbCacheGet(cacheKey);
    const fromCache = !!arrayBuffer;

    // 2. Fetch from GitHub CDN
    if (!arrayBuffer) {
      try {
        arrayBuffer = await downloadModel(url, onProgress);
        glbCacheSet(cacheKey, arrayBuffer);
        // The superseded model is dead weight, and it is large.
        // Drop it once its replacement is safely stored.
        glbCacheDeleteLegacy(this.gender);
      } catch (err) {
        console.error('[Signlytic 3D] GLB fetch failed:', err);
        this.loading = false;
        return false;
      }
    } else {
      onProgress && onProgress(1);
    }

    // 3. Parse with GLTFLoader
    const loaded = await new Promise((resolve) => {
      const loader = new THREE.GLTFLoader();
      loader.parse(arrayBuffer, '', (gltf) => {
        this._onGLTFLoaded(gltf);
        resolve(true);
      }, (err) => {
        console.error('[Signlytic 3D] GLTFLoader parse error:', err);
        resolve(false);
      });
    }).catch((err) => {   // thrown, not reported, when the file is not a model at all
      console.error('[Signlytic 3D] Not a readable model:', err);
      return false;
    });
    if (loaded) return true;

    // A damaged model. Delete the saved copy, or it would fail every time from
    // now on, and if that copy is what failed, download a fresh one.
    this.loading = false;
    const deleted = await glbCacheDelete(cacheKey);
    return fromCache && deleted ? this.load(onProgress) : false;
  }

  // ÔöÇÔöÇ GLTF loaded handler ÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇ
  _onGLTFLoaded(gltf) {
    this.model = gltf.scene;

    // Scale and position ÔÇö Mixamo avatars are typically very tall
    // Auto-scale: measure model height and fit to ~1.8 units
    const autoBox = new THREE.Box3().setFromObject(this.model);
    const autoH = autoBox.max.y - autoBox.min.y;
    const targetH = 1.8;
    const sc = autoH > 0.01 ? targetH / autoH : 1.0;
    this.model.scale.setScalar(sc);
    // Position after scaling: feet on y=0
    const posBox = new THREE.Box3().setFromObject(this.model);
    this.model.position.y = -posBox.min.y;
    this.model.rotation.y = 0; // face forward

    this.scene.add(this.model);

    // Build bone map ÔÇö match by name prefix (isBone unreliable in r128 GLTFLoader)
    const prefix = detectBonePrefix(this.model);
    if (prefix === null) {
      console.warn('[Signlytic 3D] No bone named *Hips found; this avatar cannot be posed.');
    }
    this.model.traverse(obj => {
      if (prefix === null || !obj.name || !obj.name.startsWith(prefix)) return;
      const shortName = obj.name.slice(prefix.length);
      for (const [key, bname] of Object.entries(BONE_NAMES)) {
        if (bname === shortName) {
          this.bones[key] = obj;
          this.restQ[key] = obj.quaternion.clone();
          break;
        }
      }
    });

    // Compute actual rest world directions from T-pose (Y-axis = bone pointing direction)
    // Ported from commit 4a6fa65: hardcoded rest axes do not match the Mixamo rig.
    // Rest directions are kept in full 3D: the landmark targets carry real depth
    // (see BODY_Z_SCALE), and rest space must match target space or every frame
    // picks up a spurious out-of-plane rotation.
    this.restDir = {};
    this.restWorldQ = {};
    for (const [key, bone] of Object.entries(this.bones)) {
      const wq = new THREE.Quaternion();
      bone.getWorldQuaternion(wq);
      // Bone's Y-axis in world space = the direction it points in T-pose
      this.restDir[key] = new THREE.Vector3(0, 1, 0).applyQuaternion(wq).normalize();
      // The full rest orientation, needed to place a bone whose parent has
      // itself been rotated this frame. See _driveSegment.
      this.restWorldQ[key] = wq.clone();
    }
    this._captureHandRest();
    this._initHandState();

    // Rig proportions, measured once from the T-pose. Segment lengths are fixed
    // by the bone hierarchy, and shoulder width and torso length are the
    // yardsticks the capture is mapped onto.
    {
      const wpos = (b) => { const v = new THREE.Vector3(); b.getWorldPosition(v); return v; };
      const B = this.bones;
      if (B.lArm && B.rArm && B.lForeArm && B.lHand && B.rForeArm && B.rHand) {
        const lS = wpos(B.lArm), rS = wpos(B.rArm);
        const shW = lS.distanceTo(rS);
        // Torso is measured shoulder joints to HIP JOINTS, matching MediaPipe's
        // hip landmarks 23 and 24. The Hips bone sits at the pelvis centre, a
        // little above the joints, and using it made the rig's torso read short,
        // which placed every hand slightly high.
        let torso = shW * 1.34;   // fallback if the leg bones are absent
        if (this.bones.lUpLeg && this.bones.rUpLeg) {
          const hipMidY = (wpos(this.bones.lUpLeg).y + wpos(this.bones.rUpLeg).y) / 2;
          torso = Math.abs(lS.clone().add(rS).multiplyScalar(0.5).y - hipMidY);
        } else if (this.bones.hips) {
          torso = Math.abs(lS.clone().add(rS).multiplyScalar(0.5).y - wpos(this.bones.hips).y);
        }
        this.rig = {
          shW, torso,
          lUpper: lS.distanceTo(wpos(B.lForeArm)),
          lFore:  wpos(B.lForeArm).distanceTo(wpos(B.lHand)),
          rUpper: rS.distanceTo(wpos(B.rForeArm)),
          rFore:  wpos(B.rForeArm).distanceTo(wpos(B.rHand)),
          // wrist to the tip of the middle finger, for keeping hands out of the body
          handLen: (B.lMiddle3 && B.lMiddle3.children[0])
            ? wpos(B.lHand).distanceTo(wpos(B.lMiddle3.children[0])) : 0,
        };
      }
    }

    this._measureTorso();

    const boneCount = Object.keys(this.bones).length;
    console.log(`[Signlytic 3D] Loaded ${this.gender} avatar. Bones mapped: ${boneCount}/${Object.keys(BONE_NAMES).length}`);

    // -- Post-load: measure, scale, center, frame camera --
    const bbox = new THREE.Box3().setFromObject(this.model);
    const size = new THREE.Vector3();
    bbox.getSize(size);
    console.log('[Signlytic 3D] Raw size - W:', size.x.toFixed(2), 'H:', size.y.toFixed(2), 'D:', size.z.toFixed(2));

    // Auto-scale to ~1.7m if needed
    if (size.y > 0.001 && size.y < 1.0) {
      const sf = 1.7 / size.y;
      this.model.scale.multiplyScalar(sf);
      this.model.updateMatrixWorld(true);
      console.log('[Signlytic 3D] Scaled by', sf.toFixed(1));
    }

    // Re-measure after scale
    const b2 = new THREE.Box3().setFromObject(this.model);
    const s2 = new THREE.Vector3();
    const c2 = new THREE.Vector3();
    b2.getSize(s2);
    b2.getCenter(c2);

    // Center model and put feet on ground
    this.model.position.x -= c2.x;
    this.model.position.z -= c2.z;
    this.model.position.y -= b2.min.y;

    // Frame camera: upper body (chest to head + hands visible)
    const targetY = s2.y * 0.72;
    const camZ = s2.y * 0.95;
    this.camera.position.set(0, targetY, camZ);
    this.camera.lookAt(0, targetY, 0);
    this.camera.updateProjectionMatrix();

    console.log('[Signlytic 3D] Final H:', s2.y.toFixed(2), 'W:', s2.x.toFixed(2));
    console.log('[Signlytic 3D] Camera at (0,', targetY.toFixed(2) + ',', camZ.toFixed(2) + ')');

    this.loading = false;
    this.ready   = true;
  }

  // ÔöÇÔöÇ Apply one pose frame to skeleton ÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇ
  // frame: { body: [[x,y,z]├ù33], lh: [[x,y,z]├ù21], rh: [[x,y,z]├ù21] }
  applyFrame(frame) {
    if (!this.ready || !frame) return;
    if (this._normaliser) frame = this._normaliser.normalise(frame);
    if (!frame) return;
    if (frame.body) this._drivePose(frame.body);
    // mirror: left-hand data drives the rig's right hand, and the other way
    for (const [side, hand] of [['r', frame.lh], ['l', frame.rh]]) {
      if (hand && hand.length >= 21) { this._handMissing[side] = 0; this._driveHand(hand, side); }
      else this._relaxHand(side, ++this._handMissing[side]);
    }
  }

  // ÔöÇÔöÇ Reset to T-pose ÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇ
  resetPose() {
    if (!this.ready) return;
    // Reset all bones to rest first
    for (const [key, bone] of Object.entries(this.bones)) {
      if (this.restQ[key]) bone.quaternion.copy(this.restQ[key]);
    }
    // Then drive arms to a natural resting position (slightly forward, at sides)
    // so the idle pose is arms-down rather than a raw T-pose. Ported from 4a6fa65.
    if (this.restDir) {
      const downL = new THREE.Vector3(0.15, -0.9, 0.1).normalize();
      const downR = new THREE.Vector3(-0.15, -0.9, 0.1).normalize();
      const idlePairs = [
        ['lArm', downL], ['lForeArm', downL],
        ['rArm', downR], ['rForeArm', downR],
      ];
      for (const [boneName, targetDir] of idlePairs) {
        const bone    = this.bones[boneName];
        const restDir = this.restDir[boneName];
        if (!bone || !restDir) continue;
        // Same local-space conversion as _driveSegment, but applied directly
        // instead of slerped: the idle pose should snap, not ease in.
        const deltaQ = new THREE.Quaternion().setFromUnitVectors(restDir.clone().normalize(), targetDir);
        const parentWorldQ = new THREE.Quaternion();
        if (bone.parent) bone.parent.getWorldQuaternion(parentWorldQ);
        const restWorldQ = (this.restWorldQ && this.restWorldQ[boneName])
          || parentWorldQ.clone().multiply(this.restQ[boneName] || new THREE.Quaternion());
        const localQ = parentWorldQ.clone().invert()
          .multiply(deltaQ)
          .multiply(restWorldQ);
        bone.quaternion.copy(localQ);
      }
    }
    this._initHandState();
  }

  // ÔöÇÔöÇ Upper body pose driving ÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇ
  _drivePose(body) {
    // Helper: convert normalised MediaPipe [x,y,z] to THREE.Vector3
    // MediaPipe: x=right, y=down, z=depth. Three.js: x=right, y=up, z=toward camera
    const lm = (i) => {
      if (!body[i]) return null;
      // Landmark space must match the rest directions computed at load.
      return new THREE.Vector3(
        (body[i][0] * 2 - 1),   // X not negated: the arm bone swap below
                                // already mirrors, negating here double-mirrors
        -(body[i][1] * 2 - 1),  // flip Y
        -(body[i][2] || 0) * BODY_Z_SCALE  // MediaPipe -z is toward the camera
      );
    };

    const lShoulder = lm(MP.L_SHOULDER);
    const rShoulder = lm(MP.R_SHOULDER);
    const lElbow    = lm(MP.L_ELBOW);
    const rElbow    = lm(MP.R_ELBOW);
    const lWrist    = lm(MP.L_WRIST);
    const rWrist    = lm(MP.R_WRIST);

    // ÔöÇÔöÇ Arms. Rig LEFT is driven by RIGHT landmarks, mirroring face-to-face ÔöÇÔöÇ
    const solved = ARM_IK && this.rig
      && this._solveArm('l', body, MP.R_SHOULDER, MP.R_ELBOW, MP.R_WRIST)
      && this._solveArm('r', body, MP.L_SHOULDER, MP.L_ELBOW, MP.L_WRIST);

    if (!solved) {
      // Fallback: point the bones along the captured directions. Reaches only
      // as far as the rig's own arm allows, but never fails.
      if (rShoulder && rElbow && this.bones.lArm) {
        this._driveSegment('lArm', rShoulder, rElbow, new THREE.Vector3(-1, 0, 0));
      }
      if (rElbow && rWrist && this.bones.lForeArm) {
        this._driveSegment('lForeArm', rElbow, rWrist, new THREE.Vector3(-1, 0, 0));
      }
      if (lShoulder && lElbow && this.bones.rArm) {
        this._driveSegment('rArm', lShoulder, lElbow, new THREE.Vector3(1, 0, 0));
      }
      if (lElbow && lWrist && this.bones.rForeArm) {
        this._driveSegment('rForeArm', lElbow, lWrist, new THREE.Vector3(1, 0, 0));
      }
    }

    // ÔöÇÔöÇ Spine lean (from shoulder midpoint vs hip midpoint) ÔöÇÔöÇ
    const lHip = lm(MP.L_HIP);
    const rHip = lm(MP.R_HIP);
    if (lShoulder && rShoulder && lHip && rHip && this.bones.spine1) {
      const shoulderMid = lShoulder.clone().add(rShoulder).multiplyScalar(0.5);
      const hipMid      = lHip.clone().add(rHip).multiplyScalar(0.5);
      this._driveSegment('spine1', hipMid, shoulderMid, new THREE.Vector3(0, 1, 0));
    }
  }

  // ÔöÇÔöÇ Map a captured landmark into the rig's own proportions ÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇ
  // Returns a world position, or null when the frame lacks the anchors.
  //
  // Horizontal offsets are carried in shoulder-widths and vertical ones in
  // torso lengths, each measured on the body they came from, so a capture with
  // different proportions to the avatar still lands in the right place on it.
  _landmarkToRig(body, idx, shoulderMidWorld) {
    const b = body[idx];
    const lS = body[MP.L_SHOULDER], rS = body[MP.R_SHOULDER];
    const lH = body[MP.L_HIP], rH = body[MP.R_HIP];
    if (!b || !lS || !rS || !lH || !rH) return null;

    const shW = Math.hypot(lS[0] - rS[0], lS[1] - rS[1]);
    if (!(shW > 1e-6)) return null;
    const midX = (lS[0] + rS[0]) / 2;
    const midY = (lS[1] + rS[1]) / 2;
    const midZ = ((lS[2] || 0) + (rS[2] || 0)) / 2;
    const torso = Math.abs((lH[1] + rH[1]) / 2 - midY);
    if (!(torso > 1e-6)) return null;

    return new THREE.Vector3(
      // negated: the rig's left arm is driven by right-hand landmarks
      -((b[0] - midX) / shW) * this.rig.shW + shoulderMidWorld.x,
      // landmark y grows downward; torso fractions carry the vertical
      -((b[1] - midY) / torso) * this.rig.torso + shoulderMidWorld.y,
      // MediaPipe -z points toward the camera, which is +z here
      -(((b[2] || 0) - midZ) / shW) * this.rig.shW * IK_Z_GAIN + shoulderMidWorld.z
    );
  }

  // ÔöÇÔöÇ Two-bone IK: put the wrist on its target, elbow led by the capture ÔöÇÔöÇ
  // side: 'l' | 'r' rig side. Returns false if the frame cannot be solved, so
  // the caller can fall back rather than leave the arm frozen.
  _solveArm(side, body, shIdx, elIdx, wrIdx) {
    const armBone  = this.bones[side + 'Arm'];
    const foreBone = this.bones[side + 'ForeArm'];
    const handBone = this.bones[side + 'Hand'];
    if (!armBone || !foreBone || !handBone) return false;

    const lArm = this.bones.lArm, rArm = this.bones.rArm;
    if (!lArm || !rArm) return false;
    const lP = new THREE.Vector3(), rP = new THREE.Vector3();
    lArm.getWorldPosition(lP); rArm.getWorldPosition(rP);
    const shoulderMid = lP.clone().add(rP).multiplyScalar(0.5);

    let target = this._landmarkToRig(body, wrIdx, shoulderMid);
    const elbowT = this._landmarkToRig(body, elIdx, shoulderMid);
    if (target && elbowT) target = this._keepHandOutOfTorso(target, elbowT, shoulderMid);
    if (!target || !elbowT) return false;

    const S = (side === 'l' ? lP : rP);
    const L1 = this.rig[side + 'Upper'];
    const L2 = this.rig[side + 'Fore'];
    if (!(L1 > 1e-6) || !(L2 > 1e-6)) return false;

    // Reach limit. Pull the target in rather than let the solver fail, and stop
    // just short of full extension so the elbow never locks dead straight.
    const toT = target.clone().sub(S);
    let d = toT.length();
    if (!(d > 1e-6)) return false;
    const dMax = (L1 + L2) * 0.995;
    const dMin = Math.abs(L1 - L2) + 1e-4;
    if (d > dMax) { toT.multiplyScalar(dMax / d); d = dMax; }
    else if (d < dMin) { toT.multiplyScalar(dMin / d); d = dMin; }
    const T = S.clone().add(toT);

    // Elbow sits on a circle around the shoulder-to-wrist axis. The captured
    // elbow chooses where on that circle, so the avatar bends its arm the way
    // the signer did instead of by a fixed rule.
    const axis = toT.clone().divideScalar(d);
    const cosA = Math.max(-1, Math.min(1, (L1 * L1 + d * d - L2 * L2) / (2 * L1 * d)));
    const along = L1 * cosA;
    const radius = L1 * Math.sqrt(Math.max(0, 1 - cosA * cosA));

    let perp = elbowT.clone().sub(S);
    perp.sub(axis.clone().multiplyScalar(perp.dot(axis)));
    if (perp.lengthSq() < 1e-8) {
      // Captured elbow lies on the axis, so it cannot pick a direction. Fall
      // back to pointing the elbow down and slightly back, as a human arm does.
      perp = new THREE.Vector3(0, -1, -0.3);
      perp.sub(axis.clone().multiplyScalar(perp.dot(axis)));
      if (perp.lengthSq() < 1e-8) perp = new THREE.Vector3(0, 0, -1);
    }
    perp.normalize();

    const E = S.clone().add(axis.clone().multiplyScalar(along)).add(perp.multiplyScalar(radius));

    // |E-S| is L1 and |T-E| is L2 by construction, so pointing each bone along
    // these two directions lands the wrist exactly on T.
    this._driveSegment(side + 'Arm', S, E, null);
    this._driveSegment(side + 'ForeArm', E, T, null,
      this._forearmTwist ? this._forearmTwist[side] : 0);
    return true;
  }

  // ÔöÇÔöÇ Drive a single bone segment toward a target direction ÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇ
  // boneName:  key in this.bones
  // from, to:  THREE.Vector3 world positions of parent/child joints
  // restDirOverride: fallback rest direction, used only if no auto-detected one exists
  // twist: optional roll, in radians, about the bone's own target direction.
  _driveSegment(boneName, from, to, restDirOverride, twist) {
    const bone = this.bones[boneName];
    if (!bone) return;

    // Target direction (world space)
    const targetDir = to.clone().sub(from).normalize();
    if (targetDir.length() < 0.001) return;

    // Auto-detected rest direction from T-pose (bone Y-axis in world space)
    const restDir = (this.restDir && this.restDir[boneName]) || restDirOverride;
    if (!restDir) return;

    // Delta rotation: world-space rotation from rest direction to target direction
    const deltaQ = new THREE.Quaternion().setFromUnitVectors(restDir.clone().normalize(), targetDir);
    if (twist) deltaQ.premultiply(new THREE.Quaternion().setFromAxisAngle(targetDir, twist));

    // We want the bone to end up at  deltaQ * restWorldQ, so its Y axis lands
    // on targetDir. Converting that to a local rotation:
    //
    //   boneWorldQ = parentWorldQ_now * localQ = deltaQ * restWorldQ
    //   localQ     = parentWorldQ_now^-1 * deltaQ * restWorldQ
    //
    // restWorldQ is captured from the T-pose at load. The earlier form put the
    // CURRENT parent orientation where the rest one belongs and folded in restQ
    // instead. Those agree only while the parent is still at rest, which holds
    // for an upper arm, whose parent shoulder is never driven, and fails for a
    // forearm, whose parent was rotated moments earlier in the same frame.
    // Measured on the rig, that left the forearm 72 degrees out whenever the
    // upper arm moved, and the forearm is what decides where the hand lands.
    const parentWorldQ = new THREE.Quaternion();
    if (bone.parent) {
      bone.parent.getWorldQuaternion(parentWorldQ);
    }

    const restWorldQ = (this.restWorldQ && this.restWorldQ[boneName])
      || parentWorldQ.clone().multiply(this.restQ[boneName] || new THREE.Quaternion());

    const localQ = parentWorldQ.clone().invert()
      .multiply(deltaQ)
      .multiply(restWorldQ);

    // Smooth interpolation (slerp 0.6 for responsiveness without jitter)
    bone.quaternion.slerp(localQ, 0.6);
  }

  // ── Hand rest frames, measured once from the T-pose ──────────────────────────────
  // For each hand, the rest palm frame; for each finger bone, its rest segment
  // direction and palm side, both in its PARENT's rest frame, which is the
  // frame its bend is measured and limited in.
  _captureHandRest() {
    const wpos = (b) => { const v = new THREE.Vector3(); b.getWorldPosition(v); return v; };
    const B = this.bones;
    this.handRest = {};
    for (const side of ['l', 'r']) {
      const hand = B[side + 'Hand'];
      if (!hand || !B[side + 'Index1'] || !B[side + 'Middle1'] || !B[side + 'Pinky1']) continue;
      const palm = palmBasis(wpos(hand), wpos(B[side + 'Index1']), wpos(B[side + 'Middle1']),
        wpos(B[side + 'Pinky1']), side);
      if (!palm) continue;
      const seg = {};
      for (const f of FINGER_NAMES) {
        for (let k = 1; k <= 3; k++) {
          const key = side + f + k, bone = B[key];
          const parentKey = k === 1 ? side + 'Hand' : side + f + (k - 1);
          if (!bone || !this.restWorldQ[parentKey]) continue;
          // Aim along the joint-to-joint direction, not the bone's own axis:
          // on these rigs the thumb bones' axes are 10 to 15 degrees off it.
          const child = k < 3 ? B[side + f + (k + 1)] : bone.children[0];
          let dir = child ? wpos(child).sub(wpos(bone)) : null;
          if (!dir || dir.lengthSq() < 1e-12) dir = this.restDir[key].clone();
          dir.normalize();
          const inv = this.restWorldQ[parentKey].clone().invert();
          const rl = dir.applyQuaternion(inv);
          const pl = palm.palmSide.clone().applyQuaternion(inv);
          pl.sub(rl.clone().multiplyScalar(pl.dot(rl)));
          if (pl.lengthSq() < 1e-8) continue;
          pl.normalize();
          seg[key] = { rl, pl, sl: rl.clone().cross(pl).normalize() };
        }
      }
      const mid = seg[side + 'Middle1'];
      if (mid) for (const f of ['Index', 'Ring', 'Pinky']) {
        const k1 = seg[side + f + '1'];
        if (k1) k1.together = Math.asin(Math.max(-1, Math.min(1, mid.rl.dot(k1.sl))));
      }
      if (mid) mid.together = 0;
      this.handRest[side] = { palm: palm.m, seg };
    }
  }

  // ── Hand landmarks to hand and finger bones ──────────────────────────────────
  // side: 'l' | 'r'
  // hand: [[x,y,z] x 21] MediaPipe hand landmarks
  //
  // The palm is matched first, then each finger bone is bent from where its
  // parent now carries it. The earlier version never turned the hand at all,
  // so the palm faced wherever the forearm left it, while each finger bone was
  // aimed at an absolute direction from the capture: whenever the two
  // disagreed, the knuckles absorbed the difference, up to folding the fingers
  // back through the hand, and an unconstrained roll at every joint wrung the
  // mesh like a towel.
  _driveHand(hand, side) {
    if (!hand || hand.length < 21) return;
    const rest = this.handRest && this.handRest[side];
    const handBone = this.bones[side + 'Hand'];
    if (!rest || !handBone || !handBone.parent) return;

    // Mirrored in x like the body, so data from one hand drives the rig's other.
    const C = hand.map(p => p ? new THREE.Vector3(
      -p[0], -p[1] * HAND_Y_GAIN, -(p[2] || 0) * HAND_Z_GAIN) : null);

    // 1. Palm. Turn the rig's rest palm onto the captured one.
    let corr = null;
    if (C[0] && C[5] && C[9] && C[17]) {
      const cap = palmBasis(C[0], C[5], C[9], C[17], side);
      if (cap) {
        const R = new THREE.Quaternion().setFromRotationMatrix(
          cap.m.clone().multiply(rest.palm.clone().transpose()));
        const targetWorld = R.multiply(this.restWorldQ[side + 'Hand']);
        this._shareTwist(side, handBone, targetWorld);
        const parentWorldQ = new THREE.Quaternion();
        handBone.parent.getWorldQuaternion(parentWorldQ);
        const localQ = this._limitWrist(side,
          parentWorldQ.invert().multiply(targetWorld));
        const turn = 2 * Math.acos(Math.min(1, Math.abs(handBone.quaternion.dot(localQ))));
        const maxTurn = HAND_MAX_TURN * Math.PI / 180;
        handBone.quaternion.slerp(localQ, turn * 0.6 > maxTurn ? maxTurn / turn : 0.6);
        // Where the wrist limit or smoothing left the palm short of the
        // capture, carry the finger directions round with it, so the handshape
        // stays right relative to the palm. Handshape is what tells signs apart.
        const nowWorld = new THREE.Quaternion();
        handBone.getWorldQuaternion(nowWorld);
        corr = nowWorld.multiply(targetWorld.invert());
      }
    }

    // 2. Fingers, base to tip, so each bone bends from its parent's new pose.
    for (const f of FINGER_NAMES) {
      const lms = MH[f.toUpperCase()];
      const limits = FINGER_LIMITS[f === 'Thumb' ? 'thumb' : 'finger'];
      let prevFlex = null;
      // the capture's bend at the middle joint, used to pull curling fingers together
      let midBend = 0;
      if (C[lms[0]] && C[lms[1]] && C[lms[2]]) {
        const u = C[lms[1]].clone().sub(C[lms[0]]), v = C[lms[2]].clone().sub(C[lms[1]]);
        if (u.lengthSq() > 1e-12 && v.lengthSq() > 1e-12) midBend = u.angleTo(v);
      }
      for (let k = 0; k < 3; k++) {
        const key = side + f + (k + 1);
        const bone = this.bones[key], seg = rest.seg[key];
        const a = C[lms[k]], b = C[lms[k + 1]];
        if (!bone || !seg || !a || !b || !bone.parent) continue;
        const d = b.clone().sub(a);
        if (d.lengthSq() < 1e-12) continue;
        d.normalize();
        if (corr) d.applyQuaternion(corr);
        const couple = (k === 2 && f !== 'Thumb') ? prevFlex : null;
        prevFlex = this._driveFingerBone(key, bone, seg, d, limits[k], couple, k === 0 ? midBend : 0);
      }
    }
  }

  // ── The torso as an obstacle ─────────────────────────────────────────────────
  // For each slice, from the shoulder line (0) to a little below the hip joints
  // (TORSO_SLICES / TORSO_STEPS of a torso length), the torso's half-width and its
  // front and back, measured from the rest-pose mesh in shoulder-widths and
  // relative to the shoulder joints. Arm vertices are excluded by keeping only
  // those within 0.62 shoulder-widths of the centre line; in the T-pose the
  // arms only cross that near the shoulders, so the slices above 0.25 of the
  // torso, the armpits, take the value at 0.25.
  _measureTorso() {
    this._torso = null;
    const B = this.bones;
    if (!this.rig || !B.lArm || !B.rArm || !B.lUpLeg || !B.rUpLeg || !this.model) return;
    const wpos = (b) => { const v = new THREE.Vector3(); b.getWorldPosition(v); return v; };
    this.model.updateMatrixWorld(true);
    const lS = wpos(B.lArm), rS = wpos(B.rArm);
    const shW = this.rig.shW, torso = this.rig.torso;
    const sy = (lS.y + rS.y) / 2, cx = (lS.x + rS.x) / 2, sz = (lS.z + rS.z) / 2;
    const N = TORSO_STEPS;
    const rows = Array.from({ length: TORSO_SLICES + 1 }, () => ({ hw: 0, front: -Infinity, back: Infinity, n: 0 }));
    const v = new THREE.Vector3();
    this.model.traverse((o) => {
      if (!o.isMesh || !o.geometry || !o.geometry.attributes.position) return;
      const pos = o.geometry.attributes.position;
      for (let i = 0; i < pos.count; i++) {
        v.fromBufferAttribute(pos, i).applyMatrix4(o.matrixWorld);
        const dx = Math.abs(v.x - cx) / shW;
        if (dx > 0.62) continue;
        const t = Math.round((sy - v.y) / torso * N);
        if (t < 0 || t > TORSO_SLICES) continue;
        const r = rows[t];
        r.hw = Math.max(r.hw, dx);
        r.front = Math.max(r.front, (v.z - sz) / shW);
        r.back = Math.min(r.back, (v.z - sz) / shW);
        r.n++;
      }
    });
    const top = Math.round(0.25 * N);
    if (rows.slice(top).some(r => r.n === 0)) return;   // not a body we can read
    for (let t = 0; t < top; t++) rows[t] = rows[top];
    this._setTorsoProfile(rows.map((r, t) => [t / N, r.hw, r.front, r.back]));
  }

  // The wrist, and a point halfway along the hand in the forearm's direction,
  // are each kept out; whichever needs the larger push moves the wrist target.
  _keepHandOutOfTorso(target, elbow, shoulderMid) {
    const wristOut = this._keepOutOfTorso(target, shoulderMid);
    let push = wristOut.clone().sub(target);
    const along = target.clone().sub(elbow);
    if (along.lengthSq() > 1e-12 && this.rig && this.rig.handLen) {
      along.normalize().multiplyScalar(this.rig.handLen * 0.5);
      const mid = target.clone().add(along);
      const midPush = this._keepOutOfTorso(mid, shoulderMid).sub(mid);
      if (midPush.lengthSq() > push.lengthSq()) push = midPush;
    }
    return target.clone().add(push);
  }

  // rows: [[t, halfWidth, front, back], ...] in torso lengths and shoulder-widths
  _setTorsoProfile(rows) {
    this._torso = rows ? rows.map(r => ({ t: r[0], hw: r[1], front: r[2], back: r[3] })) : null;
  }

  // A point inside the torso slice at its height is moved straight out from
  // the slice's centre until it clears the surface.
  _keepOutOfTorso(p, shoulderMid) {
    const T = this._torso;
    if (!T || !this.rig) return p;
    const shW = this.rig.shW;
    const t = (shoulderMid.y - p.y) / this.rig.torso;
    if (t < 0 || t > T[T.length - 1].t) return p;
    const f = t * TORSO_STEPS, i = Math.min(T.length - 2, Math.floor(f)), u = f - i;
    const lerp = (k) => T[i][k] * (1 - u) + T[i + 1][k] * u;
    const a = (lerp('hw') + TORSO_CLEARANCE) * shW;
    const b = ((lerp('front') - lerp('back')) / 2 + TORSO_CLEARANCE) * shW;
    const cz = shoulderMid.z + (lerp('front') + lerp('back')) / 2 * shW;
    const dx = p.x - shoulderMid.x, dz = p.z - cz;
    const r = Math.abs(dx / a) ** 4 + Math.abs(dz / b) ** 4;
    if (r >= 1) return p;
    if (r < 1e-9) return new THREE.Vector3(p.x, p.y, cz + b);   // dead centre: out the front
    const k = Math.pow(r, -0.25);
    return new THREE.Vector3(shoulderMid.x + dx * k, p.y, cz + dz * k);
  }

  // Bend one finger bone toward a world direction, within its joint limits,
  // as a pure swing from its rest pose in its parent's frame. A swing adds no
  // roll about the finger's own axis, which is what keeps the mesh from
  // twisting at the knuckles. The bend is filtered in angle space, so every
  // joint is smoothed the same way however the hand is turned.
  // couple: the middle joint's bend, for the end joint to follow, or null.
  // Returns the bend applied, in radians.
  // midBend: for a knuckle, how far the capture bends the next joint, radians.
  _driveFingerBone(key, bone, seg, targetWorld, lim, couple, midBend) {
    const parentWorldQ = new THREE.Quaternion();
    bone.parent.getWorldQuaternion(parentWorldQ);
    const t = targetWorld.clone().applyQuaternion(parentWorldQ.invert());
    const D2R = Math.PI / 180;
    const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
    let flex = Math.atan2(t.dot(seg.pl), t.dot(seg.rl));
    if (couple !== null) {
      flex = DIP_MEASURED_WEIGHT * flex + (1 - DIP_MEASURED_WEIGHT) * DIP_COUPLING * couple;
    }
    // A soft floor: near the back-bend limit the joint eases into a slight
    // bend rather than locking dead straight, which is how a real finger
    // reads when it is extended.
    if (lim.soft) {
      const lo = lim.flex[0] * D2R, w = lim.soft * D2R;
      if (flex < lo + w) flex = lo + w * Math.exp((flex - lo - w) / w);
    }
    flex = clamp(flex, lim.flex[0] * D2R, lim.flex[1] * D2R);
    let abd = Math.asin(clamp(t.dot(seg.sl), -1, 1));
    if (lim.spreadFalls && seg.together !== undefined) {
      const c = clamp((flex + (midBend || 0)) / (SPREAD_CURL_FALLOFF * D2R), 0, 1);
      abd = abd * (1 - c) + seg.together * c;
    }
    abd = clamp(abd, -lim.abd * D2R, lim.abd * D2R);
    const st = this._fingerState[key];
    if (st) { flex = st.flex.step(flex, PLAYBACK_FPS); abd = st.abd.step(abd, PLAYBACK_FPS); }
    this._setFingerBone(key, bone, seg, flex, abd);
    return flex;
  }

  _setFingerBone(key, bone, seg, flex, abd) {
    const dir = seg.rl.clone().multiplyScalar(Math.cos(flex))
      .addScaledVector(seg.pl, Math.sin(flex))
      .multiplyScalar(Math.cos(abd))
      .addScaledVector(seg.sl, Math.sin(abd))
      .normalize();
    bone.quaternion.copy(new THREE.Quaternion().setFromUnitVectors(seg.rl, dir)
      .multiply(this.restQ[key]));
  }

  // Put both hands in the relaxed pose at once, and start the finger filters
  // there. Called at load, in the idle pose, and at the start of playback.
  _initHandState() {
    this._fingerState = {};
    this._handMissing = { l: HAND_HOLD_FRAMES + 1, r: HAND_HOLD_FRAMES + 1 };
    if (!this.handRest) return;
    const D2R = Math.PI / 180;
    for (const side of ['l', 'r']) {
      const rest = this.handRest[side];
      if (!rest) continue;
      if (this.bones[side + 'Hand'] && this.restQ[side + 'Hand']) {
        this.bones[side + 'Hand'].quaternion.copy(this.restQ[side + 'Hand']);
      }
      for (const f of FINGER_NAMES) for (let k = 0; k < 3; k++) {
        const key = side + f + (k + 1), bone = this.bones[key], seg = rest.seg[key];
        if (!bone || !seg) continue;
        const flex = RELAXED_FLEX[f][k] * D2R, abd = relaxedAbd(side, f, k);
        this._fingerState[key] = { flex: new AngleFilter(flex), abd: new AngleFilter(abd) };
        this._setFingerBone(key, bone, seg, flex, abd);
      }
    }
  }

  // A hand with no data this frame: hold through a short dropout, then ease
  // the wrist straight, the fingers into the relaxed pose, and the palm's turn
  // about the forearm back to none.
  _relaxHand(side, missing) {
    if (missing <= HAND_HOLD_FRAMES || !this.handRest || !this._fingerState) return;
    const rest = this.handRest[side];
    if (!rest) return;
    const a = HAND_RELAX_RATE, D2R = Math.PI / 180;
    const hand = this.bones[side + 'Hand'];
    if (hand && this.restQ[side + 'Hand']) hand.quaternion.slerp(this.restQ[side + 'Hand'], a);
    if (this._handTwist) {
      this._handTwist[side] *= 1 - a;
      this._forearmTwist[side] *= 1 - a;
    }
    for (const f of FINGER_NAMES) for (let k = 0; k < 3; k++) {
      const key = side + f + (k + 1), bone = this.bones[key], seg = rest.seg[key], st = this._fingerState[key];
      if (!bone || !seg || !st) continue;
      st.flex.set(st.flex.x + (RELAXED_FLEX[f][k] * D2R - st.flex.x) * a);
      st.abd.set(st.abd.x + (relaxedAbd(side, f, k) - st.abd.x) * a);
      this._setFingerBone(key, bone, seg, st.flex.x, st.abd.x);
    }
  }

  // Everything that carries over from frame to frame, back to its start.
  _resetPlaybackState() {
    if (this._normaliser) this._normaliser.reset();
    this._forearmTwist = { l: 0, r: 0 };
    this._handTwist = { l: 0, r: 0 };
    this._initHandState();
  }

  // How far the palm has to turn about the forearm, measured from the forearm
  // pointing the same way with no roll of its own, is split: the forearm's
  // share is stored for the arm solve, which runs first on the next frame, and
  // the wrist takes what is left. The angle is unwrapped against the previous
  // frame, so a turn passing 180 degrees does not snap the forearm the other
  // way round.
  _shareTwist(side, handBone, targetWorld) {
    const fore = handBone.parent, key = side + 'ForeArm';
    if (!this.restDir[key] || !this.restWorldQ[key]) return;
    if (!this._forearmTwist) { this._forearmTwist = { l: 0, r: 0 }; this._handTwist = { l: 0, r: 0 }; }
    const a = new THREE.Vector3(), h = new THREE.Vector3();
    fore.getWorldPosition(a); handBone.getWorldPosition(h);
    const axis = h.sub(a);
    if (axis.lengthSq() < 1e-12) return;
    axis.normalize();
    const untwisted = new THREE.Quaternion().setFromUnitVectors(this.restDir[key], axis)
      .multiply(this.restWorldQ[key])
      .multiply(this.restQ[side + 'Hand']);
    const d = targetWorld.clone().multiply(untwisted.invert());
    let theta = 2 * Math.atan2(d.x * axis.x + d.y * axis.y + d.z * axis.z, d.w);
    const prev = this._handTwist[side];
    theta = prev + Math.atan2(Math.sin(theta - prev), Math.cos(theta - prev));
    this._handTwist[side] = theta;
    const max = FOREARM_MAX_TWIST * Math.PI / 180;
    const target = Math.max(-max, Math.min(max, FOREARM_TWIST_SHARE * theta));
    const step = FOREARM_TWIST_SHARE * HAND_MAX_TURN * Math.PI / 180;
    const cur = this._forearmTwist[side];
    this._forearmTwist[side] = cur + Math.max(-step, Math.min(step, target - cur));
  }

  // Limit how far the hand bends off the forearm, leaving its twist alone.
  _limitWrist(side, localQ) {
    const restQ = this.restQ[side + 'Hand'];
    if (!restQ) return localQ;
    // rel = swing * twist, in the hand's own rest frame, whose Y runs along it
    const rel = restQ.clone().invert().multiply(localQ);
    const twist = new THREE.Quaternion(0, rel.y, 0, rel.w);
    if (twist.lengthSq() < 1e-12) return localQ;
    twist.normalize();
    const swing = rel.clone().multiply(twist.clone().invert());
    const angle = 2 * Math.acos(Math.min(1, Math.abs(swing.w)));
    const max = WRIST_MAX_SWING * Math.PI / 180;
    if (angle <= max) return localQ;
    const limited = new THREE.Quaternion().slerp(swing, max / angle);
    return restQ.clone().multiply(limited.multiply(twist));
  }

  // ÔöÇÔöÇ Sign queue playback ÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇ
  // queue: [{ gloss, frames: [{ body, lh, rh }, ...] }, ...]
  playQueue(queue, onGlossChange, onDone) {
    this.stopQueue();
    // Fresh sequence: do not carry smoothing state over from the last one
    this._resetPlaybackState();
    this._queue         = queue;
    this._signIdx       = 0;
    this._frameIdx      = 0;
    this._paused        = false;
    this._onGlossChange = onGlossChange;
    this._onDone        = onDone;
    this._lastShown     = null;
    this._signFrames    = null;
    this._scheduleNextFrame();
  }

  // True from playQueue until the last sign ends or stopQueue is called.
  get playing() {
    return this._signIdx < this._queue.length;
  }

  // The sign being played and those after it, for carrying on in another renderer.
  get remaining() {
    return this._queue.slice(this._signIdx);
  }

  // Adds signs behind the ones being played, for live captions: calling
  // playQueue again would cut the current sign off. At most maxWaiting signs
  // wait; beyond that the oldest waiting ones are dropped, so signing keeps up
  // with the speaker. Returns how many were dropped, or -1 if nothing is
  // playing, when the caller should use playQueue.
  appendQueue(signs, maxWaiting = Infinity) {
    if (!this.playing) return -1;
    const now = this._signIdx;
    const waiting = this._queue.slice(now + 1).concat(signs);
    const dropped = Math.max(0, waiting.length - maxWaiting);
    // Signs already played keep their place, because the host counts by
    // position, but let go of their frames: captions can run for hours.
    this._queue = this._queue.slice(0, now)
      .map((s) => ({ gloss: s.gloss, frames: [] }))
      .concat(this._queue[now], waiting.slice(dropped));
    return dropped;
  }

  // Spells a word over the avatar, for words with no sign data. Without this
  // the avatar just stood still and the word was lost. Drawn inside the scene
  // so every host (extension, website, desktop) gets it. Null hides it.
  _showLetters(word) {
    if (!this.scene || !this.camera) return;
    if (!word) {
      if (this._letters) this._letters.visible = false;
      return;
    }
    const letters = Array.from(String(word).toUpperCase());
    const CARD_W = 56, CARD_H = 80, GAP = 8;
    const canvas = document.createElement('canvas');
    canvas.width  = letters.length * (CARD_W + GAP) + GAP;
    canvas.height = CARD_H + GAP * 2;
    const ctx = canvas.getContext('2d');
    ctx.font = '600 52px JetBrains Mono, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.lineWidth = 2;
    letters.forEach((letter, i) => {
      const x = GAP + i * (CARD_W + GAP);
      // Nearly solid, so the letters stay readable over the avatar's clothes
      ctx.fillStyle = 'rgba(6,20,24,0.92)';
      ctx.fillRect(x, GAP, CARD_W, CARD_H);
      ctx.strokeStyle = '#5eead4';
      ctx.strokeRect(x, GAP, CARD_W, CARD_H);
      ctx.fillStyle = '#5eead4';
      ctx.fillText(letter, x + CARD_W / 2, GAP + CARD_H / 2 + 2);
    });

    if (!this._letters) {
      this._letters = new THREE.Sprite(new THREE.SpriteMaterial({ depthTest: false, depthWrite: false }));
      this._letters.renderOrder = 10;
      this.camera.add(this._letters);
      this.scene.add(this.camera);   // children of the camera are drawn only if it is in the scene
    }
    const material = this._letters.material;
    if (material.map) material.map.dispose();
    material.map = new THREE.CanvasTexture(canvas);
    material.map.encoding  = THREE.sRGBEncoding;
    material.map.minFilter = THREE.LinearFilter;
    material.needsUpdate = true;

    // One unit in front of the camera, across the avatar's waist: clear of the
    // face, and never wider than the view however long the word is.
    const viewH = 2 * Math.tan(this.camera.fov * Math.PI / 360);
    const viewW = viewH * this.camera.aspect;
    const shape = canvas.width / canvas.height;
    const h = Math.min(viewH * 0.2, viewW * 0.94 / shape);
    this._letters.scale.set(h * shape, h, 1);
    this._letters.position.set(0, -viewH * 0.3, -1);
    this._letters.visible = true;
  }

  stopQueue() {
    clearTimeout(this._playTimer);
    this._playTimer = null;
    this._paused = false;
    this._queue = [];
    this._showLetters(null);
    this.resetPose();
  }

  pause() {
    if (!this._playTimer || this._paused) return;
    clearTimeout(this._playTimer);
    this._playTimer = null;
    this._paused = true;
  }

  resume() {
    if (!this._paused || !this._queue.length) return;
    this._paused = false;
    this._scheduleNextFrame();
  }

  _scheduleNextFrame() {
    const FPS = PLAYBACK_FPS * (this.speed || 1.0);
    this._playTimer = setTimeout(() => this._tick(), frameDelay(this, FPS));
  }

  _tick() {
    if (!this._queue.length) { this._onDone && this._onDone(); return; }

    const sign = this._queue[this._signIdx];
    if (!sign) { this._onDone && this._onDone(); return; }

    // Notify gloss change, and join this sign to the one before
    if (this._frameIdx === 0) {
      this._showLetters(sign.frames.some(Boolean) ? null : sign.gloss);
      if (this._onGlossChange) this._onGlossChange(this._signIdx);
      this._signFrames = SignBlend.framesFor(sign.frames, this._lastShown, {
        first: this._signIdx === 0,
        last:  this._signIdx === this._queue.length - 1,
      });
    }
    const frames = this._signFrames || sign.frames;

    // Apply frame
    const frame = frames[this._frameIdx];
    this.applyFrame(frame);
    if (frame) this._lastShown = frame;

    this._frameIdx++;
    if (this._frameIdx >= frames.length) {
      this._frameIdx = 0;
      this._signIdx++;
      if (this._signIdx >= this._queue.length) {
        this._showLetters(null);
        this._onDone && this._onDone();
        this.resetPose();
        return;
      }
    }

    this._scheduleNextFrame();
  }

  // ÔöÇÔöÇ Change gender (reloads GLB) ÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇ
  async changeGender(gender, onProgress) {
    if (gender === this.gender && this.ready) return;
    this.gender = gender;
    this.ready  = false;
    this.bones  = {};
    this.restQ  = {};
    // Everything below is measured from the rig being replaced, so carrying it
    // over would pose the new body with the old one's proportions.
    this.restDir    = null;
    this.restWorldQ = null;
    this.rig        = null;

    this._disposeModel();
    return this.load(onProgress);
  }

  // Removing a model from the scene leaves its shapes and textures in graphics
  // memory, so each one has to be released.
  _disposeModel() {
    if (!this.model) return;
    this.scene.remove(this.model);
    this.model.traverse((obj) => {
      if (!obj.isMesh) return;
      obj.geometry.dispose();
      if (obj.skeleton) obj.skeleton.dispose();
      for (const material of [].concat(obj.material)) {
        for (const value of Object.values(material)) if (value && value.isTexture) value.dispose();
        material.dispose();
      }
    });
    this.model = null;
  }

  // ÔöÇÔöÇ Resize handler ÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇ
  // Follows the size of the box the canvas is in, however it came to change.
  _fitToParent() {
    const box = this.canvas.parentElement;
    const w = box?.clientWidth, h = box?.clientHeight;
    if (w && h && (w !== this._width || h !== this._height)) this.resize(w, h);
  }

  resize(w, h) {
    if (!this.renderer || !this.camera) return;
    this._width  = w;
    this._height = h;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  // ÔöÇÔöÇ Destroy ÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇÔöÇ
  destroy() {
    this.stopQueue();
    if (this._rafId) cancelAnimationFrame(this._rafId);
    this._disposeModel();
    if (this.renderer) {
      this.renderer.dispose();
      this.renderer = null;
    }
    this.scene  = null;
    this.camera = null;
  }
}

// Export to window for overlay.js
window.ThreeAvatarRenderer = ThreeAvatarRenderer;
window.frameDelay = frameDelay;
// Shared so the 2D renderer normalises through the same implementation
window.PoseNormaliser = PoseNormaliser;
// Shared so every renderer joins signs the same way
window.SignBlend = SignBlend;
