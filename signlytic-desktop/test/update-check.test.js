// Telling people when a newer desktop version is out.
//
// Run with `npm test`. No network: the release list is a stand-in.
const test = require("node:test");
const assert = require("node:assert/strict");
const { compareVersions, newestDesktopVersion, checkForUpdate, RELEASES_URL } = require("../main/update-check");

const HOUR = 60 * 60 * 1000;
const START = Date.UTC(2027, 0, 1);
const tags = (...names) => names.map((tag_name) => ({ tag_name }));

// An installed copy of `version`, with its saved preferences and a clock.
function install({ version = "0.3.9", releases = tags("desktop-v0.3.13"), prefs = {}, reply } = {}) {
  const app = { version, prefs: { ...prefs }, time: START, requests: [] };
  app.launch = () => checkForUpdate({
    currentVersion: app.version,
    readPrefs: () => app.prefs,
    writePrefs: (patch) => { app.prefs = { ...app.prefs, ...patch }; },
    now: () => app.time,
    fetch: async (url, options) => {
      app.requests.push({ url, options });
      if (reply) return reply();
      return { ok: true, json: async () => releases };
    },
  });
  return app;
}

test("versions are compared as numbers, not as text", () => {
  assert.equal(compareVersions("0.3.9", "0.3.13"), -1);
  assert.equal(compareVersions("0.3.13", "0.3.9"), 1);
  assert.equal(compareVersions("0.3.13", "0.3.13"), 0);
  assert.equal(compareVersions("0.10.0", "0.9.9"), 1);
  assert.equal(compareVersions("1.0.0", "0.99.99"), 1);
});

test("the newest desktop release is found whatever order the list is in", () => {
  assert.equal(newestDesktopVersion(tags("desktop-v0.3.9", "desktop-v0.3.13", "desktop-v0.3.2")), "0.3.13");
});

test("extension releases, drafts, pre-releases and odd tags are ignored", () => {
  const releases = [
    ...tags("v0.4.9", "v9.9.9", "desktop-v0.3.12", "desktop-v9.9.9-beta", "desktop-vnext"),
    { tag_name: "desktop-v0.5.0", draft: true },
    { tag_name: "desktop-v0.6.0", prerelease: true },
    {}, null,
  ];
  assert.equal(newestDesktopVersion(releases), "0.3.12");
  assert.equal(newestDesktopVersion(tags("v0.4.9")), null);
  assert.equal(newestDesktopVersion({ message: "rate limited" }), null);
});

test("an older version is told about the newer one, with its release page", async () => {
  assert.deepEqual(await install().launch(), {
    version: "0.3.13",
    url: "https://github.com/Iyanuoluwa007/Signlytic-Overlay/releases/tag/desktop-v0.3.13",
  });
});

test("the current version, and one newer than any release, are told nothing", async () => {
  assert.equal(await install({ version: "0.3.13" }).launch(), null);
  assert.equal(await install({ version: "0.4.0" }).launch(), null);
});

test("GitHub is asked at most once a day, and the notice stays in between", async () => {
  const app = install();
  await app.launch();
  app.time += 23 * HOUR;
  assert.equal((await app.launch()).version, "0.3.13");
  assert.equal(app.requests.length, 1);
  app.time += HOUR;
  await app.launch();
  assert.equal(app.requests.length, 2);
});

test("a clock that was set back does not stop the checks", async () => {
  const app = install({ prefs: { updateCheckedAt: START + 1000 * HOUR } });
  await app.launch();
  assert.equal(app.requests.length, 1);
});

test("the notice goes once the update is installed", async () => {
  const app = install();
  await app.launch();
  app.version = "0.3.13";
  assert.equal(await app.launch(), null);
});

test("a dismissed version stays dismissed, but the one after it does not", async () => {
  const releases = tags("desktop-v0.3.13");
  const app = install({ releases, prefs: { dismissedVersion: "0.3.13" } });
  assert.equal(await app.launch(), null);
  releases.push(...tags("desktop-v0.3.14"));
  app.time += 24 * HOUR;
  assert.equal((await app.launch()).version, "0.3.14");
});

test("failures are silent, and are not retried until the next day", async () => {
  const failures = [
    () => { throw new Error("offline"); },
    () => ({ ok: false, json: async () => ({ message: "rate limited" }) }),
    () => ({ ok: true, json: async () => { throw new SyntaxError("not JSON"); } }),
  ];
  for (const reply of failures) {
    const app = install({ reply });
    assert.equal(await app.launch(), null);
    assert.equal(await app.launch(), null);
    assert.equal(app.requests.length, 1);
  }
});

test("the request says nothing about the app that sent it", async () => {
  const app = install({ version: "0.3.9" });
  await app.launch();
  const [{ url, options }] = app.requests;
  assert.equal(url, RELEASES_URL);
  assert.equal(options.credentials, "omit");
  assert.equal(options.body, undefined);
  assert.ok(!JSON.stringify(options.headers).includes("0.3.9"));
  assert.equal(options.headers["User-Agent"], "Signlytic-AI");
});
