// content_script.js - Signlytic AI Extension
// Detects page captions or falls back to microphone, injects overlay iframe
// - Caption source selectors (site-specific) -
const CAPTION_SELECTORS = [
  // YouTube
  { host: 'youtube.com',  selector: '.ytp-caption-segment',                  name: 'YouTube' },
  // BBC iPlayer
  { host: 'bbc.co.uk',   selector: '.subtitles__subtitle-body',              name: 'BBC iPlayer' },
  { host: 'bbc.co.uk',   selector: '.sp_el',                                 name: 'BBC iPlayer (sp)' },
  // Netflix
  { host: 'netflix.com', selector: '.player-timedtext-text-container span',  name: 'Netflix' },
  // Amazon Prime
  { host: 'amazon.',     selector: '.timedTextBackground',                    name: 'Amazon Prime' },
  // All4 / Channel 4
  { host: 'channel4.com',selector: '[data-testid="subtitles"]',              name: 'All4' },
  // Disney+
  { host: 'disneyplus.', selector: '.subtitle-text',                         name: 'Disney+' },
  // Apple TV+
  { host: 'tv.apple.com',selector: '[data-testid="caption-container"]',      name: 'Apple TV+' },
  // Generic fallback - any element with common caption classes/roles
  { host: null,          selector: '[class*="caption-window"] span',         name: 'Generic (caption-window)' },
  { host: null,          selector: '[class*="subtitle"] span',               name: 'Generic (subtitle)' },
];
// - State -
let overlayFrame = null;       // injected <iframe> element
let captionObserver = null;    // MutationObserver watching caption nodes
let speechRecognition = null;  // Web Speech API instance
let settings = {};
let activeSource = null;       // 'captions' | 'mic' | null
let lastSentText = '';         // debounce - avoid re-sending same sentence
let debounceTimer = null;
// Messages between this script and the panel travel by window.postMessage,
// which the web page can also use. Each panel gets a secret token, handed to
// it through extension storage (which pages cannot read), and only the
// panel's own window may send commands back.
let frameToken = null;
let frameKey = null;
function randomHex(bytes) {
  const a = new Uint8Array(bytes);
  crypto.getRandomValues(a);
  return Array.from(a, (b) => b.toString(16).padStart(2, '0')).join('');
}
// - Initialise -
function safeMessage(msg, cb) {
  try { chrome.runtime.sendMessage(msg, cb); } catch (_) {}
}
try {
  chrome.runtime.sendMessage({ type: 'GET_SETTINGS' }, (res) => {
    if (chrome.runtime.lastError) return;
    settings = res?.settings || {};
    // Switched off in the popup: add nothing to the page, read nothing, and
    // never touch the microphone. This check was missing, so "off" only
    // removed the panel from the current page and every page opened
    // afterwards got it back. Only an explicit false counts as off.
    if (settings.enabled === false) return;
    // Check exclusion list before injecting
    chrome.storage.sync.get({ excludedSites: [] }, ({ excludedSites }) => {
      if ((excludedSites || []).includes(window.location.hostname)) return;
      injectOverlay();
    });
  });
} catch (_) {}
chrome.runtime.onMessage.addListener((msg) => {
  switch (msg.type) {
    case 'INJECT_OVERLAY':
      // Re-read the saved settings rather than trusting the copy taken when
      // the page loaded: this message is how the panel comes back after being
      // switched on again, and it must not appear while switched off.
      chrome.storage.sync.get({ settings: null, excludedSites: [] }, ({ settings: saved, excludedSites }) => {
        if (saved) settings = saved;
        if (settings.enabled === false) return;
        if (!(excludedSites || []).includes(window.location.hostname)) injectOverlay();
      });
      break;
    case 'REMOVE_OVERLAY':    removeOverlay();    break;
    case 'RELAY_TEXT':        /* unused - direct post */ break;
    case 'SETTINGS_CHANGED': {
      const prevSource = settings.captionSource;
      settings = msg.settings;
      if (overlayFrame) postToOverlay({ type: 'SETTINGS_CHANGED', settings });
      // Restart detection if caption source changed
      if (msg.settings.captionSource !== prevSource) {
        stopCaptionDetection();
        stopMic();
        startCaptionDetection();
      }
      break;
    }
  }
});
// - Overlay injection -
// - Iframe position state (module-level) -
const PAD = 16;
let iframeTop  = -1; // -1 = not yet initialised
let iframeLeft = -1;
function applyIframePos() {
  if (!overlayFrame) return;
  iframeTop  = Math.max(0, Math.min(window.innerHeight - 100, iframeTop));
  iframeLeft = Math.max(0, Math.min(window.innerWidth  - 100, iframeLeft));
  overlayFrame.style.top    = iframeTop  + 'px';
  overlayFrame.style.left   = iframeLeft + 'px';
  overlayFrame.style.bottom = 'auto';
  overlayFrame.style.right  = 'auto';
}
// Module-level message listener -- always active, single registration
window.addEventListener('message', (e) => {
  if (!e.data?.type || !overlayFrame) return;
  // Only the panel itself may send these. A web page can post to this window
  // too, and must not be able to close, move or exclude the panel.
  if (e.source !== overlayFrame.contentWindow) return;
  if (e.data.type === 'PANEL_BOUNDS') {
    const { w, h } = e.data.bounds;
    if (w > 50) {
      overlayFrame.style.width  = (w + PAD * 2) + 'px';
      overlayFrame.style.height = (h + PAD * 2) + 'px';
    }
  }
  if (e.data.type === 'DRAG_DELTA') {
    iframeTop  += e.data.dy;
    iframeLeft += e.data.dx;
    applyIframePos();
  }
  if (e.data.type === 'SET_POSITION') {
    const vw = window.innerWidth, vh = window.innerHeight;
    const iw = overlayFrame.offsetWidth  || 432;
    const ih = overlayFrame.offsetHeight || 432;
    switch (e.data.position) {
      case 'bottom-right': iframeTop = vh-ih-10; iframeLeft = vw-iw-10; break;
      case 'bottom-left':  iframeTop = vh-ih-10; iframeLeft = 10;       break;
      case 'top-right':    iframeTop = 10;        iframeLeft = vw-iw-10; break;
      case 'top-left':     iframeTop = 10;        iframeLeft = 10;       break;
    }
    applyIframePos();
  }
  if (e.data.type === 'OVERLAY_CLOSED') {
    removeOverlay();
  }
  if (e.data.type === 'SWITCH_TO_CAPTIONS') {
    switchToCaptions();
  }
  if (e.data.type === 'EXCLUDE_SITE') {
    chrome.runtime.sendMessage({
      type: 'EXCLUDE_SITE',
      hostname: window.location.hostname
    });
    removeOverlay();
  }
});
function injectOverlay() {
  if (overlayFrame) return;
  // A panel left by an earlier copy of this script (after an extension
  // update) does not know this copy's token, so replace it.
  const stale = document.getElementById('signlytic-overlay-frame');
  if (stale) stale.remove();
  frameKey = 'frameToken:' + randomHex(8);
  frameToken = randomHex(16);
  const url = chrome.runtime.getURL('overlay/overlay.html') + '#' + frameKey;
  const iframe = document.createElement('iframe');
  iframe.id = 'signlytic-overlay-frame';
  // Default: bottom-right, 420x420
  const defW = 432, defH = 432;
  if (iframeTop  < 0) iframeTop  = window.innerHeight - defH - 10;
  if (iframeLeft < 0) iframeLeft = window.innerWidth  - defW - 10;
  Object.assign(iframe.style, {
    position:      'fixed',
    zIndex:        '2147483647',
    border:        'none',
    background:    'transparent',
    pointerEvents: 'all',
    width:         defW + 'px',
    height:        defH + 'px',
    top:           iframeTop  + 'px',
    left:          iframeLeft + 'px',
    bottom:        'auto',
    right:         'auto',
  });
  overlayFrame = iframe;
  iframe.addEventListener('load', () => {
    if (overlayFrame !== iframe) return;
    postToOverlay({ type: 'INIT', settings });
    safeMessage({ type: 'OVERLAY_READY' });
    // Small delay so page CC DOM (YouTube etc) has time to initialise
    setTimeout(() => startCaptionDetection(), 1500);
  });
  // The token must be in storage before the panel loads and looks for it.
  chrome.storage.local.set({ [frameKey]: frameToken }, () => {
    if (overlayFrame !== iframe) return; // removed while the token was saved
    iframe.src = url;
    document.documentElement.appendChild(iframe);
  });
}
function removeOverlay() {
  stopCaptionDetection();
  stopMic();
  if (frameKey) {
    try { chrome.storage.local.remove(frameKey); } catch (_) {}
    frameKey = null;
    frameToken = null;
  }
  if (overlayFrame) {
    overlayFrame.remove();
    overlayFrame = null;
    safeMessage({ type: 'OVERLAY_REMOVED' });
  }
}
// - Post message to overlay iframe -
function postToOverlay(data) {
  if (!overlayFrame?.contentWindow) return;
  overlayFrame.contentWindow.postMessage({ ...data, token: frameToken }, chrome.runtime.getURL('/'));
}
// - Caption detection (MutationObserver) -
// Sites where falling back to the microphone makes sense: video sites, where
// the sound of the programme is what needs signing. Auto mode uses the
// microphone only here. On any other site the microphone is used only if the
// user has chosen Microphone mode themselves.
// Hosts are matched exactly (or as a subdomain), so a lookalike such as
// youtube.com.example.net does not count. On Amazon and the BBC only the
// video pages count, not shopping or news.
const MIC_FRIENDLY_SITES = [
  { host: /(^|\.)youtube\.com$/ },
  { host: /(^|\.)bbc\.co\.uk$/,     path: /^\/iplayer(\/|$)/ },
  { host: /(^|\.)netflix\.com$/ },
  { host: /(^|\.)amazon\.[a-z.]+$/,  path: /^\/gp\/video(\/|$)/ },
  { host: /(^|\.)channel4\.com$/ },
  { host: /(^|\.)disneyplus\.[a-z.]+$/ },
  { host: /^tv\.apple\.com$/ },
  { host: /(^|\.)vimeo\.com$/ },
  { host: /(^|\.)twitch\.tv$/ },
  { host: /(^|\.)dailymotion\.com$/ },
];
function isMicFriendlySite() {
  const host = window.location.hostname;
  const path = window.location.pathname || '/';
  return MIC_FRIENDLY_SITES.some((site) => site.host.test(host) && (!site.path || site.path.test(path)));
}
function resolveSelector() {
  const host = window.location.hostname;
  for (const s of CAPTION_SELECTORS) {
    if (s.host && !host.includes(s.host)) continue;
    if (document.querySelector(s.selector)) return s;
  }
  return null;
}
function startCaptionDetection() {
  const source = settings.captionSource || 'auto';
  if (source === 'mic') {
    activeSource = 'mic';
    startMic();
    return;
  }
  if (source === 'manual') {
    // Manual mode: overlay shows a text input, user types directly
    // Content script just signals overlay to show manual input UI
    activeSource = 'manual';
    postToOverlay({ type: 'STATUS', status: 'listening', message: 'manual mode - type in overlay' });
    return;
  }
  // 'auto' or 'captions'
  const selector = resolveSelector();
  if (selector) {
    console.log('[Signlytic] Caption source: ' + selector.name);
    activeSource = 'captions';
    watchCaptionNode(selector.selector);
  } else if (source === 'captions') {
    // Explicit captions mode but none found yet -- keep polling
    waitForCaptions();
  } else {
    // Auto mode -- poll silently
    waitForCaptions();
  }
}
let captionPollInterval = null;
let bgCaptionPoll = null;
function waitForCaptions() {
  if (captionPollInterval) { clearInterval(captionPollInterval); captionPollInterval = null; }
  const source = settings.captionSource || 'auto';
  postToOverlay({ type: 'STATUS', status: 'listening', message: 'scanning for captions...' });
  let elapsed = 0;
  const COUNTDOWN_START = 5;
  captionPollInterval = setInterval(() => {
    if (!overlayFrame) { clearInterval(captionPollInterval); return; }
    elapsed++;
    const selector = resolveSelector();
    if (selector) {
      clearInterval(captionPollInterval);
      captionPollInterval = null;
      console.log('[Signlytic] Captions found: ' + selector.name);
      activeSource = 'captions';
      watchCaptionNode(selector.selector);
      postToOverlay({ type: 'STATUS', status: 'listening', message: 'captions detected - listening' });
      return;
    }
    // This list existed but was never consulted, so Auto mode asked for the
    // microphone on every kind of website after 5 seconds without captions.
    const micFallback = source === 'auto' && isMicFriendlySite();
    if (micFallback) {
      const remaining = COUNTDOWN_START - elapsed;
      if (remaining > 0) {
        postToOverlay({ type: 'COUNTDOWN', seconds: remaining, message: 'No captions. Audio in ' + remaining + '...' });
      } else if (remaining === 0) {
        clearInterval(captionPollInterval);
        captionPollInterval = null;
        console.log('[Signlytic] No captions after 5s - switching to mic');
        postToOverlay({ type: 'STATUS', status: 'listening', message: 'audio mode - speak now' });
        activeSource = 'mic';
        startMic();
        startBackgroundCaptionPoll();
        return;
      }
    }
    if (!micFallback && elapsed > 300) {
      clearInterval(captionPollInterval);
      captionPollInterval = null;
      postToOverlay({ type: 'STATUS', status: 'idle', message: 'no captions found - enable CC' });
    }
  }, 1000);
}
let captionNotifyCount = 0;
const CAPTION_NOTIFY_MAX = 3;
const CAPTION_NOTIFY_INTERVAL = 120000; // 2 minutes

function startBackgroundCaptionPoll() {
  stopBackgroundCaptionPoll();
  captionNotifyCount = 0;
  bgCaptionPoll = setInterval(() => {
    if (!overlayFrame) { stopBackgroundCaptionPoll(); return; }
    if (captionNotifyCount >= CAPTION_NOTIFY_MAX) { stopBackgroundCaptionPoll(); return; }
    const selector = resolveSelector();
    if (selector) {
      captionNotifyCount++;
      postToOverlay({ type: 'CAPTION_AVAILABLE', source: selector.name, count: captionNotifyCount });
      if (captionNotifyCount >= CAPTION_NOTIFY_MAX) {
        stopBackgroundCaptionPoll();
      } else {
        // Pause polling for 2 mins before next notification
        clearInterval(bgCaptionPoll);
        bgCaptionPoll = setTimeout(() => startBackgroundCaptionPoll(), CAPTION_NOTIFY_INTERVAL);
      }
    }
  }, 3000);
}
function stopBackgroundCaptionPoll() {
  if (bgCaptionPoll) { clearInterval(bgCaptionPoll); bgCaptionPoll = null; }
}
function switchToCaptions() {
  stopMic();
  activeSource = 'captions';
  const selector = resolveSelector();
  if (selector) {
    watchCaptionNode(selector.selector);
    postToOverlay({ type: 'STATUS', status: 'listening', message: 'captions detected - listening' });
  }
}
// Track when captions were last seen -- used to detect CC being turned off
let lastCaptionSeen = 0;
let captionWatchdogTimer = null;
function watchCaptionNode(selector) {
  // Watchdog: if no caption text seen for 4s, assume CC turned off -- go back to polling
  function resetWatchdog() {
    clearTimeout(captionWatchdogTimer);
    captionWatchdogTimer = setTimeout(() => {
      const nodes = document.querySelectorAll(selector);
      if (!nodes.length || !Array.from(nodes).some(n => n.textContent.trim())) {
        // Captions gone -- stop current observer and restart polling
        stopCaptionDetection();
        postToOverlay({ type: 'STATUS', status: 'listening', message: 'waiting for captions...' });
        waitForCaptions();
      } else {
        resetWatchdog();
      }
    }, 4000);
  }
  // Observe the document body for new caption text nodes matching selector
  captionObserver = new MutationObserver(() => {
    const nodes = document.querySelectorAll(selector);
    if (!nodes.length) return;
    const text = Array.from(nodes)
      .map(n => n.textContent.trim())
      .filter(Boolean)
      .join(' ')
      .replace(/\s+/g, ' ')
      .trim();
    if (text && text !== lastSentText) {
      lastCaptionSeen = Date.now();
      resetWatchdog();
      debouncedSend(text, 'captions');
    }
  });
  resetWatchdog(); // start watchdog immediately
  captionObserver.observe(document.body, {
    childList: true,
    subtree: true,
    characterData: true,
  });
}
function stopCaptionDetection() {
  clearTimeout(captionWatchdogTimer);
  captionWatchdogTimer = null;
  if (captionPollInterval) { clearInterval(captionPollInterval); captionPollInterval = null; }
  if (captionObserver) {
    captionObserver.disconnect();
    captionObserver = null;
  }
}
// - Microphone fallback (Web Speech API) -
function startMic() {
  if (!('webkitSpeechRecognition' in window) && !('SpeechRecognition' in window)) {
    console.warn('[Signlytic] Web Speech API not available in this browser.');
    postToOverlay({ type: 'STATUS', status: 'error', message: 'Speech recognition not available' });
    return;
  }
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  speechRecognition = new SpeechRecognition();
  speechRecognition.lang = 'en-GB';
  speechRecognition.continuous = true;
  speechRecognition.interimResults = true;
  speechRecognition.maxAlternatives = 1;
  speechRecognition.onstart = () => {
    console.log('[Signlytic] Microphone started (en-GB).');
    postToOverlay({ type: 'STATUS', status: 'listening' });
  };
  let interimTimer = null;
  speechRecognition.onresult = (event) => {
    speechRecognition._abortedCount = 0; // recognition is genuinely working again
    let finalText = '';
    let interimText = '';
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const transcript = event.results[i][0].transcript.trim();
      if (event.results[i].isFinal) {
        finalText += transcript + ' ';
      } else {
        interimText += transcript;
      }
    }
    if (finalText.trim()) {
      clearTimeout(interimTimer);
      debouncedSend(finalText.trim(), 'mic');
    } else if (interimText.trim()) {
      // Show live text in overlay immediately
      postToOverlay({ type: 'INTERIM_TEXT', text: interimText.trim() });
      // Also translate interim after 1.5s if no final result arrives
      // This handles continuous speech where isFinal is delayed
      clearTimeout(interimTimer);
      if (interimText.trim().length >= 3) {
        interimTimer = setTimeout(() => {
          debouncedSend(interimText.trim(), 'mic');
        }, 500);
      }
    }
  };
  speechRecognition.onerror = (e) => {
    console.warn('[Signlytic] Speech recognition error:', e.error);
    if (e.error === 'not-allowed' || e.error === 'service-not-allowed') {
      speechRecognition._fatalError = true;
      postToOverlay({ type: 'STATUS', status: 'error', message: 'Microphone permission denied' });
    } else if (e.error === 'no-speech' || e.error === 'audio-capture') {
      // Transient errors -- allow restart
    } else if (e.error === 'network') {
      speechRecognition._fatalError = true;
      postToOverlay({ type: 'STATUS', status: 'error', message: 'Speech recognition network error' });
    } else if (e.error === 'aborted') {
      // Fires when recognition is stopped/restarted programmatically in quick
      // succession. Not fatal, but an instant restart in onend produces a
      // tight abort/restart cycle, so onend debounces and eventually gives up.
      speechRecognition._abortedCount = (speechRecognition._abortedCount || 0) + 1;
    }
  };
  speechRecognition.onend = () => {
    // Do not restart after fatal errors (prevents infinite loop)
    if (speechRecognition && speechRecognition._fatalError) {
      console.warn('[Signlytic] Speech recognition stopped due to fatal error');
      return;
    }
    const rec = speechRecognition;
    const restart = () => {
      try {
        // Only auto-restart if user explicitly set captionSource to 'mic',
        // and only if this recognition instance is still the active one
        if (rec === speechRecognition && overlayFrame && settings.enabled && (settings.captionSource === 'mic' || (settings.captionSource === 'auto' && activeSource === 'mic'))) {
          speechRecognition.start();
        }
      } catch (_) {}
    };
    // 'aborted' restart limiting: back off, and give up after 5 in a row
    const aborted = (rec && rec._abortedCount) || 0;
    if (aborted >= 5) {
      console.warn('[Signlytic] Speech recognition aborted ' + aborted + ' times in a row, giving up');
      postToOverlay({ type: 'STATUS', status: 'error', message: 'Speech recognition keeps aborting' });
      return;
    }
    if (aborted > 0) {
      setTimeout(restart, 500 * aborted);
      return;
    }
    restart();
  };
  speechRecognition.start();
}
function stopMic() {
  if (speechRecognition) {
    speechRecognition.onend = null; // prevent auto-restart
    speechRecognition.stop();
    speechRecognition = null;
  }
}
// - Debounced text send -
function debouncedSend(text, source) {
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(() => {
    if (text === lastSentText) return;
    lastSentText = text;
    postToOverlay({ type: 'TRANSLATE', text, source });
  }, 150); // 150ms debounce - catches rapid caption updates
}
