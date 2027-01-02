// Finds out whether a newer desktop release exists, so the app can say so.
//
// Only a notice, never an install: the builds are not code-signed, so macOS
// would reject a downloaded update and Windows would show SmartScreen again.
//
// The request carries no version, ID or usage data. Everything Electron-specific
// is passed in, so this file can be tested with plain Node.
const RELEASES_URL =
  "https://api.github.com/repos/Iyanuoluwa007/Signlytic-Overlay/releases?per_page=100";
const RELEASE_PAGE = "https://github.com/Iyanuoluwa007/Signlytic-Overlay/releases/tag/";
// The same repository holds the extension's releases, tagged vX.Y.Z.
const TAG = /^desktop-v(\d+\.\d+\.\d+)$/;
const DAY_MS = 24 * 60 * 60 * 1000;
const TIMEOUT_MS = 10000;

// Number by number, because as text "0.3.9" sorts after "0.3.13".
function compareVersions(a, b) {
  const left = String(a).split(".").map(Number);
  const right = String(b).split(".").map(Number);
  for (let i = 0; i < Math.max(left.length, right.length); i++) {
    const diff = (left[i] || 0) - (right[i] || 0);
    if (diff) return Math.sign(diff);
  }
  return 0;
}

// The highest desktop version in GitHub's list of releases, or null. Compares
// them all rather than taking the first, since the list is ordered by date.
function newestDesktopVersion(releases) {
  if (!Array.isArray(releases)) return null;
  let newest = null;
  for (const release of releases) {
    if (!release || release.draft || release.prerelease) continue;
    const match = TAG.exec(release.tag_name || "");
    if (match && (!newest || compareVersions(match[1], newest) > 0)) newest = match[1];
  }
  return newest;
}

function releaseUrl(version) {
  return RELEASE_PAGE + "desktop-v" + version;
}

// Resolves to { version, url } when there is something to tell the user, and
// to null otherwise, including on any failure: being offline is not news.
async function checkForUpdate({ currentVersion, readPrefs, writePrefs, fetch, now = Date.now }) {
  let latest = readPrefs().latestVersion || null;
  const last = Number(readPrefs().updateCheckedAt) || 0;
  const elapsed = now() - last;

  // A last check in the future means the clock was changed, so check again
  // rather than waiting for that date to come round.
  if (elapsed < 0 || elapsed >= DAY_MS) {
    // Saved before the request, so a failed one also counts towards the day.
    writePrefs({ updateCheckedAt: now() });
    try {
      const res = await fetch(RELEASES_URL, {
        // GitHub refuses requests with no user agent, and Electron's own one
        // names the app version and the operating system.
        headers: { Accept: "application/vnd.github+json", "User-Agent": "Signlytic-AI" },
        credentials: "omit",
        signal: AbortSignal.timeout(TIMEOUT_MS),
      });
      const found = res.ok ? newestDesktopVersion(await res.json()) : null;
      if (found) {
        latest = found;
        // Kept so the notice is still there when the app is reopened today.
        writePrefs({ latestVersion: found });
      }
    } catch {
      // No network, a timeout or a reply that is not JSON
    }
  }

  if (!latest || compareVersions(latest, currentVersion) <= 0) return null;
  if (readPrefs().dismissedVersion === latest) return null;
  return { version: latest, url: releaseUrl(latest) };
}

module.exports = { compareVersions, newestDesktopVersion, checkForUpdate, RELEASES_URL };
