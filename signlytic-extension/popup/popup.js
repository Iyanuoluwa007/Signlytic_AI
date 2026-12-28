// The version shown is read from the manifest, so it cannot fall behind.
{
  const tag = document.getElementById('version-tag');
  if (tag) tag.textContent = 'v' + chrome.runtime.getManifest().version;
}
// popup.js: Signlytic AI Extension Popup

const SOURCE_HINTS = {
  auto:     'Detects page captions, falls back to mic on video sites',
  captions: 'Only reads page captions (YouTube CC, BBC, Netflix…)',
  mic:      'Uses your microphone only',
  manual:   'Type text directly in the overlay panel',
};

// ─── DOM refs ────────────────────────────────────────────────────────────────
const toggleEnabled   = document.getElementById('toggle-enabled');
const statusIndicator = document.getElementById('status-indicator');
const statusMsg       = document.getElementById('status-msg');
const speedSlider     = document.getElementById('speed-slider');
const speedVal        = document.getElementById('speed-val');
const sourceHint      = document.getElementById('source-hint');
const avatarSection   = document.getElementById('avatar-section');

// ─── Load settings from storage ─────────────────────────────────────────────
chrome.runtime.sendMessage({ type: 'GET_SETTINGS' }, (res) => {
  const s = res?.settings || {};
  applyToUI(s);
});

// ─── Apply settings to popup UI ──────────────────────────────────────────────
function applyToUI(s) {
  toggleEnabled.checked = !!s.enabled;
  updateStatusIndicator(s.enabled);

  setActiveOpt('captionSource', s.captionSource || 'auto');
  setActiveOpt('renderMode',    s.renderMode    || '2d');
  setActiveOpt('avatarGender',  s.avatarGender  || 'male');
  setActiveOpt('position',      s.position      || 'bottom-right');
  setActiveOpt('size',          s.size          || 'medium');

  const speed = s.signSpeed || 1.0;
  speedSlider.value = speed;
  speedVal.textContent = speed.toFixed(1) + 'x';

  updateSourceHint(s.captionSource || 'auto');
  updateAvatarSection(s.renderMode || '2d');
}

// ─── Option group helper ──────────────────────────────────────────────────────
function setActiveOpt(key, val) {
  const group = document.querySelector(`[data-key="${key}"]`);
  if (!group) return;
  group.querySelectorAll('.opt-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.val === val);
  });
}

// ─── Option group click wiring ────────────────────────────────────────────────
document.querySelectorAll('[data-key]').forEach(group => {
  group.addEventListener('click', (e) => {
    const btn = e.target.closest('.opt-btn');
    if (!btn) return;

    const key = group.dataset.key;
    const val = btn.dataset.val;

    setActiveOpt(key, val);
    sendPatch({ [key]: val });

    if (key === 'captionSource') updateSourceHint(val);
    if (key === 'renderMode')    updateAvatarSection(val);
  });
});

// ─── Power toggle ─────────────────────────────────────────────────────────────
toggleEnabled.addEventListener('change', () => {
  const enabled = toggleEnabled.checked;
  updateStatusIndicator(enabled);
  chrome.runtime.sendMessage({ type: 'TOGGLE_ENABLED', enabled });
});

// ─── Speed slider ─────────────────────────────────────────────────────────────
speedSlider.addEventListener('input', () => {
  const val = parseFloat(speedSlider.value);
  speedVal.textContent = val.toFixed(1) + 'x';
});
speedSlider.addEventListener('change', () => {
  sendPatch({ signSpeed: parseFloat(speedSlider.value) });
});

// ─── Helpers ──────────────────────────────────────────────────────────────────
function sendPatch(patch) {
  chrome.runtime.sendMessage({ type: 'SETTINGS_UPDATED', patch });
}

function updateStatusIndicator(enabled) {
  statusIndicator.classList.toggle('on', !!enabled);
  statusMsg.textContent = enabled ? 'active, overlay injected' : 'paused, click to enable';
}

function updateSourceHint(source) {
  if (sourceHint) sourceHint.textContent = SOURCE_HINTS[source] || '';
}

function updateAvatarSection(renderMode) {
  if (avatarSection) {
    avatarSection.style.display = renderMode === '3d' ? '' : 'none';
  }
}


// --- Site exclusion UI ---
(function() {
  const notice = document.getElementById('excluded-notice');
  const hostEl = document.getElementById('exc-hostname');
  const btnUn  = document.getElementById('btn-unexclude');
  if (!notice || !btnUn) return;

  // Get current tab hostname
  chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
    if (!tabs[0]?.url) return;
    let hostname;
    try { hostname = new URL(tabs[0].url).hostname; } catch (_) { return; }
    if (!hostname) return;

    chrome.storage.sync.get({ excludedSites: [] }, ({ excludedSites }) => {
      if (excludedSites.includes(hostname)) {
        notice.style.display = 'block';
        hostEl.textContent = hostname + ' is excluded';
      }
    });

    btnUn.addEventListener('click', () => {
      chrome.storage.sync.get({ excludedSites: [] }, ({ excludedSites }) => {
        const updated = excludedSites.filter(h => h !== hostname);
        chrome.storage.sync.set({ excludedSites: updated }, () => {
          notice.style.display = 'none';
          // Re-inject overlay on the tab
          if (tabs[0]?.id) {
            chrome.tabs.sendMessage(tabs[0].id, { type: 'INJECT_OVERLAY' }).catch(() => {});
          }
        });
      });
    });
  });
})();
