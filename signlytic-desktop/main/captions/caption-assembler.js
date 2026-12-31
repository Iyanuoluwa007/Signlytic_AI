// Turns the Live Captions buffer into finalised sentences.
//
// The buffer is not a stream. It is a rolling window that Windows rewrites in
// place: text is appended, earlier words are corrected, punctuation changes
// after the fact ("yesterday. Thank you" became "yesterday, thank you" in
// testing), and once it is long enough the oldest lines scroll away. It also
// still holds whatever was said before we attached.
//
// So this class does four things:
//   1. On attach, swallows the existing buffer so old speech is not replayed,
//      unless the reader saw the window empty first (startEmpty).
//   2. Only releases a sentence once it is settled - either more text has
//      arrived after it, or it has stopped changing for a moment.
//   3. Matches on normalised text, so a late punctuation or casing fix does
//      not make an already-emitted sentence look new. It counts copies, so a
//      sentence the speaker really says twice in a row, which is in the buffer
//      twice, is still released twice.
//   4. Releases the words after the last full stop once they stop changing.
//      Live Captions adds the full stop only when more is said, so the last
//      thing said before a pause would otherwise never be released. When the
//      sentence does go on, only the words not yet released are emitted.
//
// Kept free of Electron and Node APIs so it can be tested directly.

// A sentence ends at . ! or ? only when a space or the end of the buffer
// follows. Without that, the full stop inside "3.50" or "example.com" split one
// sentence into two halves, and each half was signed as its own sentence.
const SENTENCE_END = /[.!?]+["')\]]*(?:\s+|$)/;

// Compare on words only: Live Captions revises punctuation and casing after
// the fact, and those revisions must not read as a new sentence.
function normalise(s) {
  return s
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

// Split into sentences, keeping any trailing fragment separate. The fragment
// is whatever is still being spoken and is never emitted as-is.
function splitSentences(text) {
  const out = [];
  let rest = text.replace(/\s+/g, " ").trim();
  for (;;) {
    const m = rest.match(SENTENCE_END);
    if (!m) break;
    const end = m.index + m[0].length;
    const sentence = rest.slice(0, end).trim();
    if (sentence) out.push(sentence);
    rest = rest.slice(end);
  }
  return { sentences: out, fragment: rest.trim() };
}

// Words in the form normalise() compares, as an array.
function toWords(s) {
  const norm = normalise(s);
  return norm ? norm.split(" ") : [];
}

// Drop the first `count` normalised words from a text, keeping the casing and
// punctuation of the rest. Counted per token because one token can hold
// several normalised words ("don't" is "don t").
function dropWords(text, count) {
  const tokens = text.trim().split(/\s+/);
  let i = 0;
  for (let n = 0; i < tokens.length && n < count; i++) n += toWords(tokens[i]).length;
  return tokens.slice(i).join(" ");
}

// Line up words already released with the start of `words`, allowing for the
// odd correction. Either side may be the longer one. Returns how many words of
// each are covered, or null when the two are not the same speech.
function alignStart(released, words) {
  const n = released.length;
  const m = words.length;
  if (!n || !m) return null;
  // Edit distance between every pair of openings.
  const d = [];
  for (let i = 0; i <= n; i++) {
    d.push([i]);
    for (let j = 1; j <= m; j++) {
      d[i][j] = i === 0 ? j : Math.min(
        d[i - 1][j] + 1,
        d[i][j - 1] + 1,
        d[i - 1][j - 1] + (released[i - 1] === words[j - 1] ? 0 : 1)
      );
    }
  }
  // One side is always used up. On a tie, cover more: repeating a word already
  // signed is what this is here to prevent.
  let best = { released: n, words: m, cost: d[n][m] };
  const consider = (i, j) => {
    const longer = i + j > best.released + best.words;
    if (d[i][j] < best.cost || (d[i][j] === best.cost && longer)) {
      best = { released: i, words: j, cost: d[i][j] };
    }
  };
  for (let j = 1; j <= m; j++) consider(n, j);
  for (let i = 1; i <= n; i++) consider(i, m);
  return best.cost * 3 <= Math.min(best.released, best.words) ? best : null;
}

class CaptionAssembler {
  // stableMs: how long a trailing sentence must stop changing before it is
  //   treated as finished. Live Captions keeps refining the newest sentence,
  //   so releasing it immediately produces half-corrected text.
  // fragmentMs: the same for words with no full stop yet. Longer, because a
  //   speaker drawing breath mid-sentence looks just like one who has finished.
  // minWords: drop noise like a stray "I." that the recogniser emits mid-phrase.
  constructor({ stableMs = 1200, fragmentMs = 2000, minWords = 2 } = {}) {
    this.stableMs = stableMs;
    this.fragmentMs = fragmentMs;
    this.minWords = minWords;
    this.reset();
  }

  reset() {
    this.primed = false;
    this.lastEmittedNorm = null;
    this.pendingSentence = null;
    this.pendingSince = 0;
    this.lastBuffer = "";
    // The unfinished words at the end of the buffer, and since when.
    this.fragment = "";
    this.fragmentSince = 0;
    // True while the fragment is the one found on attaching, unchanged.
    this.fragmentIsOld = false;
    // Words released from a fragment whose sentence has not finished yet.
    this.releasedWords = [];
    // Every sentence we have already seen, normalised. Seeded on attach with
    // whatever was already on screen so prior speech is never replayed.
    this.seen = new Set();
    this.seenOrder = [];
    // How many copies of each sentence have been released or were already on
    // screen, so a second copy in the buffer can be told from the first one
    // read again.
    this.copies = new Map();
    // Which copy of its words the held tail sentence and the fragment are.
    this.pendingCopy = 1;
    this.fragmentCopy = 1;
  }

  // The reader saw the window with no captions in it, so whatever arrives first
  // is new speech and not history. Does nothing once captions have begun.
  startEmpty() {
    this.primed = true;
  }

  _remember(norm) {
    if (this.seen.has(norm)) return;
    this.seen.add(norm);
    this.seenOrder.push(norm);
    // Bound the history; the caption window itself only holds a few lines.
    if (this.seenOrder.length > 200) {
      const old = this.seenOrder.shift();
      this.seen.delete(old);
      this.copies.delete(old);
    }
  }

  // Feed a raw buffer. Returns an array of newly finalised sentences.
  push(buffer, now = Date.now()) {
    if (typeof buffer !== "string" || !buffer.trim()) return [];
    if (buffer === this.lastBuffer) return this._checkPendingTimeout(now);
    this.lastBuffer = buffer;

    const { sentences, fragment } = splitSentences(buffer);
    // Number each sentence by which copy of its words it is, counting from the
    // start of the buffer: the second "Thank you." in the buffer is copy 2.
    const counted = new Map();
    const copyOf = sentences.map((s) => {
      const n = normalise(s);
      const k = (counted.get(n) || 0) + 1;
      counted.set(n, k);
      return k;
    });
    this.fragmentCopy = (counted.get(normalise(fragment)) || 0) + 1;
    if (normalise(fragment) !== normalise(this.fragment)) {
      this.fragmentSince = now;
      this.fragmentIsOld = !this.primed;
    }
    this.fragment = fragment;

    // First buffer after attaching: treat everything already there as history.
    if (!this.primed) {
      this.primed = true;
      sentences.forEach((s, i) => {
        const n = normalise(s);
        this._remember(n);
        this.copies.set(n, Math.max(this.copies.get(n) || 0, copyOf[i]));
      });
      // A fragment in flight when we attached is mid-sentence; let it complete.
      return [];
    }

    const candidates = sentences;
    const out = [];

    // Anything with text after it is settled: Live Captions has moved on.
    const settled = fragment ? candidates : candidates.slice(0, -1);
    settled.forEach((s, i) => {
      const fresh = this._accept(s, copyOf[i]);
      if (fresh) out.push(fresh);
    });

    // The final sentence with nothing after it may still be revised, so hold
    // it until it stops changing.
    if (!fragment && candidates.length) {
      const tail = candidates[candidates.length - 1];
      if (this.pendingSentence !== tail) {
        this.pendingSentence = tail;
        this.pendingSince = now;
      }
      this.pendingCopy = copyOf[candidates.length - 1];
    } else {
      this.pendingSentence = null;
    }

    return out.concat(this._checkPendingTimeout(now));
  }

  _checkPendingTimeout(now) {
    if (!this.pendingSentence) return this._checkFragmentTimeout(now);
    if (now - this.pendingSince < this.stableMs) return [];
    const s = this.pendingSentence;
    this.pendingSentence = null;
    const fresh = this._accept(s, this.pendingCopy);
    return fresh ? [fresh] : [];
  }

  // Release the trailing words once the speaker has paused.
  _checkFragmentTimeout(now) {
    if (!this.fragment || now - this.fragmentSince < this.fragmentMs) return [];
    const words = toWords(this.fragment);

    // On screen when we attached and nobody has added to it since: old speech.
    // Counting it as released keeps it from being signed when it is completed.
    if (this.fragmentIsOld) {
      this.fragmentIsOld = false;
      this.releasedWords = words;
      return [];
    }

    if (words.length < this.minWords) return [];
    const norm = words.join(" ");
    if (this._released(norm, this.fragmentCopy) || this._extendsSeen(norm)) return [];

    const match = alignStart(this.releasedWords, words);
    // Shorter than what was released: a revision in progress, nothing new.
    if (match && match.released < this.releasedWords.length) return [];
    const fresh = match ? dropWords(this.fragment, match.words) : this.fragment;
    this.releasedWords = words;
    return fresh ? [fresh] : [];
  }

  // Whether this copy of a sentence has already been released, or was on
  // screen when the reader attached.
  _released(norm, copy) {
    return (this.copies.get(norm) || 0) >= copy;
  }

  // Live Captions sometimes merges an already-released sentence into a longer
  // one when it revises punctuation, so a sentence that simply extends
  // something we have seen is a rewrite, not new speech.
  _extendsSeen(norm) {
    for (const prev of this.seen) {
      if (norm.startsWith(prev + " ")) return true;
    }
    return false;
  }

  // Returns the part of a finished sentence that has not been released yet:
  // usually all of it, or "" when there is nothing new in it.
  //
  // `copy` says which copy of these words in the buffer this is. Only a copy
  // beyond those already released is new speech.
  _accept(sentence, copy = 1) {
    const words = toWords(sentence);
    if (words.length < this.minWords) return "";
    const norm = words.join(" ");
    if (this._released(norm, copy)) return "";

    // A repeat of a whole sentence is new speech, not a rewrite of the first.
    const rewrite = !this.seen.has(norm) && this._extendsSeen(norm);
    this._remember(norm);
    this.copies.set(norm, copy);
    if (rewrite) return "";

    // Some or all of it may have gone out already, during a pause. Words left
    // over belong to the next sentence.
    const match = alignStart(this.releasedWords, words);
    this.releasedWords = match ? this.releasedWords.slice(match.released) : [];
    this.lastEmittedNorm = norm;
    return match ? dropWords(sentence, match.words) : sentence;
  }
}

module.exports = { CaptionAssembler, splitSentences, normalise };
