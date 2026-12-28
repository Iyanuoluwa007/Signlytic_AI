// What the Chrome extension does on a page, checked against its real source.
//
// These tests load signlytic-extension/content_script.js and background.js
// into a fake page and a fake browser: no Chrome, no network, no microphone.
// They exist because two privacy bugs shipped in 0.4.4 without anyone seeing
// them: the popup's off switch was ignored on newly opened pages, and Auto
// mode asked for the microphone on every kind of website.
//
// Time is a fake clock moved by hand, so nothing here waits. The fake browser
// answers asynchronously, as Chrome does; answering at once would run the
// script's callbacks before the script has finished loading.
//
// Run with: node --test tests/extension/extension-privacy.test.js

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const EXTENSION = path.join(__dirname, "..", "..", "signlytic-extension");
const OVERLAY = fs.readFileSync(path.join(EXTENSION, "overlay", "overlay.js"), "utf8");
const CONTENT_SCRIPT = fs.readFileSync(path.join(EXTENSION, "content_script.js"), "utf8");
const BACKGROUND = fs.readFileSync(path.join(EXTENSION, "background.js"), "utf8");
const MANIFEST = JSON.parse(fs.readFileSync(path.join(EXTENSION, "manifest.json"), "utf8"));

function fakeClock() {
  let now = 0;
  let nextId = 1;
  const timers = [];
  const add = (fn, ms, repeat) => {
    const timer = { id: nextId++, fn, at: now + ms, ms, repeat, dead: false };
    timers.push(timer);
    return timer.id;
  };
  const cancel = (id) => {
    const timer = timers.find((t) => t.id === id);
    if (timer) timer.dead = true;
  };
  return {
    setTimeout: (fn, ms = 0) => add(fn, ms, false),
    setInterval: (fn, ms) => add(fn, ms, true),
    clearTimeout: cancel,
    clearInterval: cancel,
    now: () => now,
    advance(ms) {
      const end = now + ms;
      for (;;) {
        const due = timers.filter((t) => !t.dead && t.at <= end).sort((a, b) => a.at - b.at)[0];
        if (!due) break;
        now = due.at;
        if (due.repeat) due.at += due.ms;
        else due.dead = true;
        due.fn();
      }
      now = end;
    },
  };
}

// Loads the content script as a page on `host` would, with the given saved
// settings, and reports what it did.
function openPage({
  host = "example.org",
  pathname = "/",
  settings = { enabled: true, captionSource: "auto" },
  excludedSites = [],
  captionsOnPage = false,
  // Whether a video is playing. Auto mode only falls back to the microphone
  // while one is, so the video-site tests need one.
  videoPlaying = true,
} = {}) {
  const clock = fakeClock();
  const docListeners = {};
  const page = { captions: captionsOnPage, captionText: "hello", observers: [], videoPlaying, visibility: "visible", overlays: 0, micStarts: 0, micRunning: false, statuses: [], toPanel: [], src: null, excludeRequests: 0 };
  const stored = { settings, excludedSites, local: {} };
  const listeners = [];
  const windowListeners = [];
  const pageWindow = { name: "the web page" };

  const frame = {
    style: {},
    offsetWidth: 432,
    offsetHeight: 432,
    contentWindow: {
      postMessage: (message) => {
        page.toPanel.push(message);
        if (message.type === "STATUS" || message.type === "COUNTDOWN") page.statuses.push(message.message);
      },
    },
    appended: false,
    addEventListener: (event, fn) => { if (event === "load") frame.onload = fn; },
    remove: () => { if (frame.appended) { frame.appended = false; page.overlays -= 1; } },
  };

  class FakeSpeechRecognition {
    start() { page.micStarts += 1; page.micRunning = true; }
    stop() { page.micRunning = false; }
  }

  const sandbox = {
    console: { log() {}, warn() {} },
    setTimeout: clock.setTimeout,
    clearTimeout: clock.clearTimeout,
    setInterval: clock.setInterval,
    clearInterval: clock.clearInterval,
    Date: { now: clock.now },
    MutationObserver: class { constructor(fn) { this.fn = fn; } observe() { page.observers.push(this.fn); } disconnect() { page.observers = page.observers.filter((f) => f !== this.fn); } },
    chrome: {
      runtime: {
        lastError: null,
        sendMessage: (message, reply) => {
          if (message.type === "EXCLUDE_SITE") page.excludeRequests += 1;
          if (message.type === "GET_SETTINGS" && reply) {
            clock.setTimeout(() => reply({ settings: stored.settings }), 0);
          }
        },
        onMessage: { addListener: (fn) => listeners.push(fn) },
        getURL: (file) => "chrome-extension://test/" + file,
      },
      storage: {
        sync: {
          get: (defaults, reply) => {
            const answer = {};
            for (const key of Object.keys(defaults)) {
              answer[key] = stored[key] === undefined ? defaults[key] : stored[key];
            }
            clock.setTimeout(() => reply(answer), 0);
          },
        },
        local: {
          set: (value, done) => { Object.assign(stored.local, value); if (done) clock.setTimeout(done, 0); },
          remove: (key) => { delete stored.local[key]; },
        },
      },
    },
    crypto: require("node:crypto").webcrypto,
    Uint8Array,
    document: {
      getElementById: () => null,
      createElement: () => frame,
      documentElement: {
        appendChild: (el) => {
          el.appended = true;
          page.overlays += 1;
          page.src = el.src;
          clock.setTimeout(() => { if (el.onload) el.onload(); }, 0); // the panel page loads later
        },
      },
      body: {},
      querySelector: (sel) => (sel === "video" ? (page.videoPlaying ? {} : null) : (page.captions ? {} : null)),
      querySelectorAll: (sel) => (sel === "video"
        ? (page.videoPlaying ? [{ paused: false, ended: false, readyState: 4 }] : [])
        : (page.captions ? [{ textContent: page.captionText }] : [])),
      addEventListener: (event, fn) => { (docListeners[event] = docListeners[event] || []).push(fn); },
      get visibilityState() { return page.visibility; },
    },
  };
  sandbox.window = {
    location: { hostname: host, pathname, href: "https://" + host + pathname },
    innerHeight: 800,
    innerWidth: 1200,
    addEventListener: (event, fn) => { if (event === "message") windowListeners.push(fn); },
    webkitSpeechRecognition: FakeSpeechRecognition,
  };

  vm.createContext(sandbox);
  vm.runInContext(CONTENT_SCRIPT, sandbox);

  return {
    page,
    stored,
    wait: (ms) => clock.advance(ms),
    // A message from the extension's background script or popup.
    receive: (message) => { listeners.forEach((fn) => fn(message)); clock.advance(1); },
    // A window message, as sent by the panel or by the web page itself.
    sandbox,
    // The viewer switches to another tab, or back.
    setVisible: (visible) => {
      page.visibility = visible ? "visible" : "hidden";
      (docListeners.visibilitychange || []).forEach((fn) => fn());
      clock.advance(1);
    },
    // The page changes address without reloading, as YouTube does.
    navigate: (pathname) => {
      sandbox.window.location.pathname = pathname;
      sandbox.window.location.href = "https://" + host + pathname;
      clock.advance(1100);
    },
    windowMessage: (data, from) => {
      const source = from === "panel" ? frame.contentWindow : pageWindow;
      windowListeners.forEach((fn) => fn({ data, source }));
      clock.advance(1);
    },
  };
}

const ON_AUTO = { enabled: true, captionSource: "auto" };
const OFF_AUTO = { enabled: false, captionSource: "auto" };

// ---------------------------------------------------------------------------
// The off switch
// ---------------------------------------------------------------------------

test("switched off: a newly opened page gets no panel and no microphone", () => {
  for (const host of ["example.org", "www.youtube.com", "meet.example.com"]) {
    const { page, wait } = openPage({ host, settings: OFF_AUTO });
    wait(60_000);
    assert.equal(page.overlays, 0, `${host}: panel was added`);
    assert.equal(page.micStarts, 0, `${host}: microphone was started`);
    assert.deepEqual(page.statuses, [], `${host}: caption scanning started`);
  }
});

test("switched off: a page with captions is not read either", () => {
  const { page, wait } = openPage({ host: "www.youtube.com", settings: OFF_AUTO, captionsOnPage: true });
  wait(60_000);
  assert.equal(page.overlays, 0);
  assert.deepEqual(page.statuses, []);
});

test("switched off: an inject message does not bring the panel back", () => {
  const { page, receive } = openPage({ settings: OFF_AUTO });
  receive({ type: "INJECT_OVERLAY" });
  assert.equal(page.overlays, 0);
});

test("switched back on: the inject message adds the panel, using the saved settings", () => {
  const { page, stored, receive, wait } = openPage({ settings: OFF_AUTO });
  wait(1000);
  assert.equal(page.overlays, 0);
  stored.settings = ON_AUTO; // what the background script saves before it sends the message
  receive({ type: "INJECT_OVERLAY" });
  assert.equal(page.overlays, 1);
});

test("switched on while a panel is showing: a remove message takes it away and stops the microphone", () => {
  const { page, wait, receive } = openPage({ host: "www.youtube.com", settings: { enabled: true, captionSource: "mic" } });
  wait(3000);
  assert.equal(page.overlays, 1);
  assert.equal(page.micRunning, true);
  receive({ type: "REMOVE_OVERLAY" });
  assert.equal(page.overlays, 0);
  assert.equal(page.micRunning, false);
});

test("never set: with no saved on/off value the extension is on, as installed", () => {
  const { page, wait } = openPage({ settings: { captionSource: "captions" } });
  wait(1000);
  assert.equal(page.overlays, 1);
});

test("an excluded site gets no panel", () => {
  const { page, wait } = openPage({ host: "example.org", settings: ON_AUTO, excludedSites: ["example.org"] });
  wait(60_000);
  assert.equal(page.overlays, 0);
  assert.equal(page.micStarts, 0);
});

// ---------------------------------------------------------------------------
// When the microphone is used
// ---------------------------------------------------------------------------

test("Auto mode on an ordinary website never starts the microphone", () => {
  for (const host of ["example.org", "mail.example.com", "meet.example.com", "docs.example.net"]) {
    const { page, wait } = openPage({ host, settings: ON_AUTO });
    wait(10 * 60_000);
    assert.equal(page.overlays, 1, `${host}: panel missing`);
    assert.equal(page.micStarts, 0, `${host}: microphone was started`);
    assert.ok(!page.statuses.some((s) => /audio/i.test(s || "")), `${host}: audio countdown was shown`);
  }
});

test("Auto mode on a video site falls back to the microphone after the 5 second countdown", () => {
  for (const [host, pathname] of [
    ["www.youtube.com", "/watch"], ["www.bbc.co.uk", "/iplayer/episode/x"], ["www.netflix.com", "/watch/1"],
    ["www.channel4.com", "/programmes/x"], ["www.amazon.co.uk", "/gp/video/detail/x"],
  ]) {
    const { page, wait } = openPage({ host, pathname, settings: ON_AUTO });
    wait(1500 + 4900); // panel load delay, then just short of 5 seconds
    assert.equal(page.micStarts, 0, `${host}: microphone started early`);
    wait(1000);
    assert.equal(page.micStarts, 1, `${host}: microphone did not start`);
  }
});

test("Auto mode never starts the microphone on shopping, news or lookalike sites", () => {
  for (const [host, pathname] of [
    ["www.amazon.co.uk", "/dp/B000000000"],   // Amazon shopping, not Prime Video
    ["www.bbc.co.uk", "/news/uk-1"],          // BBC News, not iPlayer
    ["youtube.com.example.net", "/watch"],    // a lookalike host
    ["notnetflix.com", "/"],
  ]) {
    const { page, wait } = openPage({ host, pathname, settings: ON_AUTO });
    wait(10 * 60_000);
    assert.equal(page.micStarts, 0, `${host}${pathname}: microphone was started`);
  }
});

test("switched off: choosing a caption source in the popup starts nothing", () => {
  for (const captionSource of ["mic", "auto", "captions"]) {
    const { page, wait, receive } = openPage({ host: "www.youtube.com", settings: OFF_AUTO });
    wait(1000);
    receive({ type: "SETTINGS_CHANGED", settings: { enabled: false, captionSource } });
    wait(10 * 60_000);
    assert.equal(page.micStarts, 0, `${captionSource}: microphone started while switched off`);
    assert.equal(page.overlays, 0, `${captionSource}: panel added while switched off`);
  }
});

test("an excluded site: choosing Microphone in the popup does not start the microphone there", () => {
  const { page, wait, receive } = openPage({ host: "example.org", settings: ON_AUTO, excludedSites: ["example.org"] });
  wait(1000);
  receive({ type: "SETTINGS_CHANGED", settings: { enabled: true, captionSource: "mic" } });
  wait(60_000);
  assert.equal(page.micStarts, 0);
});

test("switching off through a settings change stops the microphone and removes the panel", () => {
  const { page, wait, receive } = openPage({ host: "example.org", settings: { enabled: true, captionSource: "mic" } });
  wait(3000);
  assert.equal(page.micRunning, true);
  receive({ type: "SETTINGS_CHANGED", settings: { enabled: false, captionSource: "mic" } });
  wait(60_000);
  assert.equal(page.micRunning, false);
  assert.equal(page.overlays, 0);
});

test("Auto mode goes back to captions, and turns the microphone off, when captions appear", () => {
  const { page, wait } = openPage({ host: "www.youtube.com", settings: ON_AUTO });
  wait(1500 + 6000);
  assert.equal(page.micRunning, true, "microphone fallback did not start");
  page.captions = true; // the viewer turns captions on
  wait(10_000);
  assert.equal(page.micRunning, false, "microphone still on after captions appeared");
});

test("Auto mode on a video site with captions uses the captions, not the microphone", () => {
  const { page, wait } = openPage({ host: "www.youtube.com", settings: ON_AUTO, captionsOnPage: true });
  wait(60_000);
  assert.equal(page.overlays, 1);
  assert.equal(page.micStarts, 0);
});

test("Captions mode and Manual mode never start the microphone, on any site", () => {
  for (const captionSource of ["captions", "manual"]) {
    for (const host of ["example.org", "www.youtube.com"]) {
      const { page, wait } = openPage({ host, settings: { enabled: true, captionSource } });
      wait(10 * 60_000);
      assert.equal(page.micStarts, 0, `${captionSource} on ${host}`);
    }
  }
});

test("Microphone mode starts the microphone wherever the panel is showing", () => {
  const { page, wait } = openPage({ host: "example.org", settings: { enabled: true, captionSource: "mic" } });
  wait(3000);
  assert.equal(page.micStarts, 1);
});

// ---------------------------------------------------------------------------
// The background script's part of the off switch
// ---------------------------------------------------------------------------

function loadBackground({ tabs, settings }) {
  const sent = [];
  const stored = { settings };
  let onMessage;
  let onInstalled;
  const sandbox = {
    console: { log() {} },
    setTimeout: () => 0,
    URL,
    chrome: {
      runtime: {
        onInstalled: { addListener: (fn) => { onInstalled = fn; } },
        onMessage: { addListener: (fn) => { onMessage = fn; } },
      },
      storage: {
        sync: {
          get: (key, reply) => reply({ settings: stored.settings }),
          set: (value, done) => { Object.assign(stored, value); if (done) done(); },
        },
      },
      tabs: {
        query: (filter, reply) => reply(filter.active ? tabs.filter((t) => t.active) : tabs),
        sendMessage: (tabId, message) => { sent.push({ tabId, type: message.type }); return Promise.resolve(); },
        onRemoved: { addListener() {} },
        onUpdated: { addListener() {} },
      },
      webNavigation: { onBeforeNavigate: { addListener() {} } },
    },
  };
  vm.createContext(sandbox);
  vm.runInContext(BACKGROUND, sandbox);
  return { sent, stored, popupSends: (message) => onMessage(message, {}, () => {}), installed: () => onInstalled({ reason: "update" }) };
}

const THREE_TABS = [{ id: 1, active: false }, { id: 2, active: true }, { id: 3, active: false }];

test("turning off in the popup removes the panel from every open tab", () => {
  const { sent, stored, popupSends } = loadBackground({ tabs: THREE_TABS, settings: ON_AUTO });
  popupSends({ type: "TOGGLE_ENABLED", enabled: false });
  assert.equal(stored.settings.enabled, false);
  assert.deepEqual(sent, [
    { tabId: 1, type: "REMOVE_OVERLAY" },
    { tabId: 2, type: "REMOVE_OVERLAY" },
    { tabId: 3, type: "REMOVE_OVERLAY" },
  ]);
});

test("turning on in the popup adds the panel to the tab being looked at", () => {
  const { sent, stored, popupSends } = loadBackground({ tabs: THREE_TABS, settings: OFF_AUTO });
  popupSends({ type: "TOGGLE_ENABLED", enabled: true });
  assert.equal(stored.settings.enabled, true);
  assert.deepEqual(sent, [{ tabId: 2, type: "INJECT_OVERLAY" }]);
});

// ---------------------------------------------------------------------------
// Permissions
// ---------------------------------------------------------------------------

test("the manifest asks only for permissions the code uses", () => {
  const source = CONTENT_SCRIPT + BACKGROUND
    + fs.readFileSync(path.join(EXTENSION, "popup", "popup.js"), "utf8")
    + fs.readFileSync(path.join(EXTENSION, "overlay", "overlay.js"), "utf8");
  // Each permission and the browser API that needs it.
  const needs = {
    storage: /chrome\.storage\b/,
    tabs: /\btabs?\b[^\n]*\.url\b/,
    webNavigation: /chrome\.webNavigation\b/,
    scripting: /chrome\.scripting\b/,
    activeTab: /a^/, // grants nothing the extension's host access does not already give
  };
  assert.deepEqual([...MANIFEST.permissions].sort(), ["storage", "tabs", "webNavigation"]);
  for (const permission of MANIFEST.permissions) {
    assert.ok(needs[permission], `no reason recorded for ${permission}`);
    assert.match(source, needs[permission], `${permission} is requested but not used`);
  }
});

// ---------------------------------------------------------------------------
// Messages between the page and the panel
// ---------------------------------------------------------------------------
//
// The panel is an iframe on someone else's web page, and window messages can
// be sent by that page as well as by the extension. A page must not be able to
// close the panel, exclude its own site, or make the panel sign its text.

test("a web page cannot close the panel or add itself to the excluded sites", () => {
  for (const type of ["OVERLAY_CLOSED", "EXCLUDE_SITE"]) {
    const { page, wait, windowMessage } = openPage({ settings: { enabled: true, captionSource: "captions" } });
    wait(1000);
    windowMessage({ type }, "page");
    assert.equal(page.overlays, 1, `${type} from the page closed the panel`);
    assert.equal(page.excludeRequests, 0, `${type} from the page excluded the site`);
  }
});

test("the panel itself can still close the panel and exclude the site", () => {
  const closed = openPage({ settings: { enabled: true, captionSource: "captions" } });
  closed.wait(1000);
  closed.windowMessage({ type: "OVERLAY_CLOSED" }, "panel");
  assert.equal(closed.page.overlays, 0);

  const excluded = openPage({ settings: { enabled: true, captionSource: "captions" } });
  excluded.wait(1000);
  excluded.windowMessage({ type: "EXCLUDE_SITE" }, "panel");
  assert.equal(excluded.page.overlays, 0);
  assert.equal(excluded.page.excludeRequests, 1);
});

test("the panel's token is kept in extension storage, never in the page", () => {
  const { page, stored, wait } = openPage({ settings: { enabled: true, captionSource: "captions" } });
  wait(1000);
  const [key, token] = Object.entries(stored.local)[0];
  assert.match(token, /^[0-9a-f]{32}$/);
  assert.ok(page.src.endsWith("#" + key), "panel URL should carry only the storage key");
  assert.ok(!page.src.includes(token), "the token is visible in the panel URL");
  assert.ok(page.toPanel.length > 0 && page.toPanel.every((m) => m.token === token),
    "every message to the panel should carry the token");
});

test("removing the panel deletes its token", () => {
  const { stored, wait, receive } = openPage({ settings: { enabled: true, captionSource: "captions" } });
  wait(1000);
  receive({ type: "REMOVE_OVERLAY" });
  assert.deepEqual(stored.local, {});
});

// Loads overlay.js as the panel page, with its storage holding `token` under
// the key in its URL, and records what it shows in its status line.
function openPanel({ token = "a".repeat(32), hashKey = "frameToken:0011223344556677" } = {}) {
  const clock = fakeClock();
  const shown = [];
  const listeners = [];
  const store = { [hashKey]: token };
  // Every DOM element is a stand-in that accepts any use; only the status
  // line's text is recorded.
  const anything = () => new Proxy(function () {}, {
    get: (target, key) => {
      if (key === Symbol.toPrimitive) return () => 0;
      if (key === "length") return 0;
      if (!(key in target)) target[key] = anything();
      return target[key];
    },
    apply: () => anything(),
    construct: () => anything(),
  });
  const statusText = new Proxy(anything(), {
    set: (target, key, value) => { if (key === "textContent") shown.push(value); return true; },
  });
  const sandbox = {
    console: { log() {}, warn() {}, error() {} },
    setTimeout: clock.setTimeout, clearTimeout: clock.clearTimeout,
    setInterval: clock.setInterval, clearInterval: clock.clearInterval,
    requestAnimationFrame: (fn) => clock.setTimeout(fn, 16),
    location: { hash: "#" + hashKey },
    document: {
      getElementById: (id) => (id === "status-text" ? statusText : anything()),
      createElement: () => anything(),
      querySelectorAll: () => [],
      addEventListener() {},
    },
    chrome: {
      runtime: { getURL: (f) => "chrome-extension://test/" + f, sendMessage() {} },
      storage: {
        local: {
          get: (key, reply) => clock.setTimeout(() => reply({ [key]: store[key] }), 0),
          remove: (key) => { delete store[key]; },
        },
      },
    },
    fetch: () => new Promise(() => {}),
    ThreeAvatarRenderer: anything(),
    ResizeObserver: class { observe() {} disconnect() {} },
    MutationObserver: class { observe() {} disconnect() {} },
    Image: class {},
    performance: { now: clock.now },
    Date, Math, JSON, Promise, Array, Object, Number, String, Map, Set,
  };
  sandbox.window = new Proxy(sandbox, {
    get: (target, key) => {
      if (key === "addEventListener") return (event, fn) => { if (event === "message") listeners.push(fn); };
      if (key === "parent") return { postMessage() {} };
      return key in target ? target[key] : undefined;
    },
  });
  sandbox.addEventListener = sandbox.window.addEventListener;
  vm.createContext(sandbox);
  vm.runInContext(OVERLAY, sandbox);
  return {
    shown, store,
    send: (data) => { listeners.forEach((fn) => fn({ data })); clock.advance(1); },
    wait: (ms) => clock.advance(ms),
  };
}

test("the panel ignores messages without its token, from the page or anyone else", () => {
  const panel = openPanel();
  panel.wait(10);
  panel.send({ type: "STATUS", status: "error", message: "forged by the page" });
  panel.send({ type: "STATUS", status: "error", message: "wrong token", token: "b".repeat(32) });
  assert.ok(!panel.shown.some((t) => /forged|wrong/.test(t)), "a message without the token was obeyed");
});

test("the panel obeys messages carrying its token, and removes the token from storage", () => {
  const token = "c".repeat(32);
  const panel = openPanel({ token });
  panel.send({ type: "STATUS", status: "listening", message: "sent before the token was read", token });
  panel.wait(10);
  panel.send({ type: "STATUS", status: "listening", message: "genuine", token });
  assert.ok(panel.shown.includes("sent before the token was read"), "an early genuine message was lost");
  assert.ok(panel.shown.includes("genuine"));
  assert.deepEqual(panel.store, {});
});

test("a panel opened without a storage key obeys nothing", () => {
  const panel = openPanel({ hashKey: "" });
  panel.wait(10);
  panel.send({ type: "STATUS", status: "error", message: "no key", token: "a".repeat(32) });
  assert.ok(!panel.shown.includes("no key"));
});

// ---------------------------------------------------------------------------
// Found by the browser test session on 28 December 2026 (0.4.5)
// ---------------------------------------------------------------------------

test("an update keeps the saved settings, including switched off", () => {
  const { stored, installed } = loadBackground({ tabs: [], settings: { enabled: false, captionSource: "captions", signSpeed: 1.5 } });
  installed();
  assert.equal(stored.settings.enabled, false, "an update switched the extension back on");
  assert.equal(stored.settings.captionSource, "captions");
  assert.equal(stored.settings.signSpeed, 1.5);
  assert.ok("avatarGender" in stored.settings, "settings never saved should get their defaults");
});

test("a first install writes the defaults", () => {
  const { stored, installed } = loadBackground({ tabs: [], settings: undefined });
  installed();
  assert.equal(stored.settings.enabled, true);
});

test("Auto mode does not switch to the microphone during a pause, once captions have been seen", () => {
  const { page, wait } = openPage({ host: "www.youtube.com", pathname: "/watch", settings: ON_AUTO, captionsOnPage: true });
  wait(3000);
  // A caption is read on this video...
  page.captionText = "we're no strangers to love";
  page.observers.forEach((fn) => fn());
  wait(500);
  assert.ok(page.toPanel.some((m) => m.type === "TRANSLATE"), "the caption was not signed");
  page.captions = false;           // ...then an instrumental pause
  wait(60_000);
  assert.equal(page.micStarts, 0);
});

test("a new video starts afresh: queued signs are cleared", () => {
  const { page, wait, navigate } = openPage({ host: "www.youtube.com", pathname: "/watch", settings: { enabled: true, captionSource: "captions" } });
  wait(3000);
  navigate("/watch2");
  assert.ok(page.toPanel.some((m) => m.type === "CLEAR_QUEUE"), "the panel was not told to clear");
});

test("Auto mode does not use the microphone on a video site when nothing is playing", () => {
  const { page, wait } = openPage({ host: "www.netflix.com", settings: ON_AUTO, videoPlaying: false });
  wait(10 * 60_000);
  assert.equal(page.micStarts, 0);
});

test("only the tab being looked at listens", () => {
  const { page, wait, setVisible } = openPage({ host: "example.org", settings: { enabled: true, captionSource: "mic" } });
  wait(3000);
  assert.equal(page.micRunning, true);
  setVisible(false);
  assert.equal(page.micRunning, false, "a hidden tab kept listening");
  wait(60_000);
  assert.equal(page.micRunning, false, "a hidden tab started listening again");
  setVisible(true);
  assert.equal(page.micRunning, true, "the microphone did not come back with the tab");
});

test("a background tab does not start the microphone at all", () => {
  // Hidden from the start, as a tab loaded in the background is.
  const opened = openPage({ host: "example.org", settings: { enabled: true, captionSource: "mic" } });
  opened.setVisible(false);
  const before = opened.page.micStarts;
  opened.wait(60_000);
  assert.equal(opened.page.micStarts, before);
});

test("captions: only the words a growing caption adds are signed", () => {
  const { sandbox } = openPage();
  const add = sandbox.newCaptionWords;
  assert.equal(add("", "hello"), "hello");
  assert.equal(add("hello", "hello and"), "and");
  assert.equal(add("hello and", "hello and welcome"), "welcome");
  // A caption box that rolls over to the next line
  assert.equal(add("people can discover their true talents", "their true talents and passions"), "and passions");
  assert.equal(add("something else entirely", "a new line"), "a new line");
  assert.equal(add("hello and welcome", "hello and welcome"), "");
});

test("captions: YouTube's own settings notice is not signed", () => {
  const { sandbox } = openPage();
  assert.equal(sandbox.cleanCaptionText("English (auto-generated) Click for settings"), "");
  assert.equal(sandbox.cleanCaptionText("English Click for settings so we begin"), "so we begin");
  // As YouTube really writes it, with two spaces.
  assert.equal(sandbox.cleanCaptionText("English Click  for settings"), "");
  assert.equal(sandbox.cleanCaptionText("well\nEnglish (auto-generated)  Click  for settings then"), "well then");
});

test("Vimeo and Prime Video captions are recognised", () => {
  const src = fs.readFileSync(path.join(EXTENSION, "content_script.js"), "utf8");
  assert.match(src, /host: 'vimeo\.com',\s+selector: '\.vp-captions'/);
  assert.match(src, /host: 'primevideo\.com',\s+selector: '\.timedTextBackground'/);
});

test("the generic caption match is used only on pages with a video", () => {
  const withVideo = openPage({ host: "example.org", captionsOnPage: true, videoPlaying: true });
  assert.ok(withVideo.sandbox.resolveSelector(), "captions next to a video were not found");
  const noVideo = openPage({ host: "example.org", captionsOnPage: true, videoPlaying: false });
  assert.equal(noVideo.sandbox.resolveSelector(), null, "page text was treated as captions");
});

test("the popup reads its version from the manifest", () => {
  const html = fs.readFileSync(path.join(EXTENSION, "popup", "popup.html"), "utf8");
  assert.ok(!/v\d+\.\d+\.\d+/.test(html.match(/version-tag[^<]*<\/span>/)[0]), "a version is hard-coded in the popup");
});
