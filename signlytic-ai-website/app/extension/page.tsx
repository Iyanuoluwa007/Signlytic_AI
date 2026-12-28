"use client";

import { useEffect } from "react";
import Signable from "@/components/Signable";

// Where the Sponsor link points. Until a GitHub Sponsors profile is
// approved this redirects to the plain profile page rather than a
// sponsor page, so switch it to whichever platform is live first.
const SPONSOR_URL = "https://github.com/sponsors/Iyanuoluwa007";

const DOWNLOAD_URL = "https://github.com/Iyanuoluwa007/Signlytic-Overlay/releases/download/v0.4.9/signlytic-extension.zip";

// Desktop builds. The app and the extension are released from the overlay
// repo, separately from the main project, so the two version streams do not
// have to move together. Both platforms ship from the same tag.
const DESKTOP_WINDOWS_URL = "https://github.com/Iyanuoluwa007/Signlytic-Overlay/releases/download/desktop-v0.3.12/Signlytic.AI.Setup.0.3.12.exe";
// Universal build, Apple silicon and Intel in one file, which is why it is
// larger than the Windows installer.
const DESKTOP_MAC_URL = "https://github.com/Iyanuoluwa007/Signlytic-Overlay/releases/download/desktop-v0.3.11/Signlytic.AI-0.3.11-universal.dmg";

export default function ExtensionPage() {
  // Arriving from another page with a hash (the home page links here as
  // /extension#desktop) does not scroll on its own: the App Router resets
  // scroll position on route change and the target is only in the DOM after
  // this page renders. Do it here once layout has settled.
  useEffect(() => {
    const id = window.location.hash.slice(1);
    if (!id) return;
    const el = document.getElementById(id);
    if (!el) return;
    // Not scrollIntoView: the page sets scroll-behavior:smooth globally, which
    // would animate a jump of a couple of thousand pixels. Landing directly is
    // what someone following a link expects. NAV_OFFSET keeps the heading
    // clear of the sticky nav.
    const jump = () => {
      const NAV_OFFSET = 80;
      const top = el.getBoundingClientRect().top + window.scrollY - NAV_OFFSET;
      window.scrollTo({ top: Math.max(0, top), behavior: "instant" as ScrollBehavior });
    };
    // Timers rather than requestAnimationFrame: rAF does not fire while the
    // tab is not producing frames (backgrounded, or restored into a hidden
    // window), and the jump would silently never happen. The second pass
    // corrects the position once late layout, fonts and images have settled.
    const t1 = setTimeout(jump, 0);
    const t2 = setTimeout(jump, 250);
    return () => { clearTimeout(t1); clearTimeout(t2); };
  }, []);

  return (
    <div className="min-h-screen bg-[#08090d] antialiased selection:bg-[#0e7c6b]/30 selection:text-white">
      {/* Nav */}
      <nav className="border-b border-white/[0.04] bg-[#08090d]/80 backdrop-blur-2xl sticky top-0 z-50">
        <div className="max-w-[1120px] mx-auto px-6 h-14 flex items-center justify-between">
          <a href="/" className="flex items-center gap-2">
            <div className="w-6 h-6 rounded-md bg-[#0e7c6b] flex items-center justify-center">
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="white" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>
            </div>
            <span className="font-semibold text-[13px] text-white/80">Signlytic AI</span>
            <span className="text-white/50 text-[13px] mx-1">/</span>
            <span className="text-white/55 text-[13px]">Browser Extension</span>
          </a>
          <a href="/" className="text-[12px] text-white/50 hover:text-white/70 transition-colors">&larr; Back to site</a>
        </div>
      </nav>

      <main id="main" tabIndex={-1} className="outline-none">
      {/* Hero */}
      <section className="relative pt-24 pb-20 overflow-hidden">
        <div className="absolute top-0 left-1/2 -translate-x-1/2 w-[800px] h-[500px] bg-[radial-gradient(ellipse_at_center,rgba(14,124,107,0.06)_0%,transparent_70%)] pointer-events-none" />

        <div className="relative max-w-[680px] mx-auto px-6 text-center">
          {/* Badge - now Beta */}
          <div className="inline-flex items-center gap-2 border border-[#0e7c6b]/30 bg-[#0e7c6b]/10 rounded-full px-4 py-1.5 mb-8">
            <span className="w-1.5 h-1.5 rounded-full bg-[#5eead4] shadow-[0_0_6px_rgba(94,234,212,0.7)] animate-pulse" />
            <span className="text-[11px] font-semibold text-[#5eead4] tracking-wide uppercase">Beta Available Now</span>
          </div>

          {/* Icon */}
          <div className="w-16 h-16 rounded-2xl bg-white/[0.03] border border-white/[0.06] flex items-center justify-center mx-auto mb-8">
            <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#5eead4" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
              <circle cx="12" cy="12" r="10"/>
              <path d="M2 12h20"/>
              <path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/>
            </svg>
          </div>

          <h1 className="text-[clamp(1.8rem,4.5vw,2.8rem)] font-bold text-white leading-[1.1] tracking-[-0.03em] mb-5">
            <Signable text="BSL signing from any screen caption">
              BSL signing from
              <br />
              <span className="text-[#5eead4]">any screen caption</span>
            </Signable>
          </h1>

          <p className="text-white/55 text-[16px] leading-relaxed max-w-lg mx-auto mb-10">
            <Signable text="A Chrome extension that detects live captions on YouTube, BBC iPlayer, Netflix and more, and translates them into BSL signing in real time.">
              A Chrome extension that detects live captions on YouTube, BBC iPlayer, Netflix and more - and translates them into BSL signing in real time.
            </Signable>
          </p>

          {/* How it works */}
          <div className="flex items-center justify-center gap-2 mb-12 text-[12px] text-white/50 flex-wrap">
            <span className="px-3 py-1.5 bg-white/[0.03] border border-white/[0.06] rounded-lg">Screen captions</span>
            <span>&#8594;</span>
            <span className="px-3 py-1.5 bg-white/[0.03] border border-white/[0.06] rounded-lg">Text to glosses</span>
            <span>&#8594;</span>
            <span className="px-3 py-1.5 bg-[#0e7c6b]/10 border border-[#0e7c6b]/20 rounded-lg text-[#5eead4]">BSL signing overlay</span>
          </div>

          {/* Download CTA */}
          <div className="flex flex-col sm:flex-row items-center justify-center gap-3 mb-6">
            <a
              href={DOWNLOAD_URL}
              className="inline-flex items-center gap-2.5 bg-[#0e7c6b] hover:bg-[#0e7c6b]/90 text-white font-semibold px-7 py-3 rounded-xl text-[14px] transition-all hover:-translate-y-0.5 hover:shadow-[0_0_30px_rgba(14,124,107,0.35)]"
            >
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
              Download Beta - v0.4.9
            </a>
            <a
              href="https://github.com/Iyanuoluwa007/Signlytic-Overlay"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-2 border border-white/[0.08] text-white/55 hover:text-white/70 hover:border-white/20 font-medium px-5 py-3 rounded-xl text-[13px] transition-all"
            >
              View on GitHub
              <span>&#8599;</span>
            </a>
          </div>

          <p className="text-[11px] text-white/50">
            Chrome only &middot; Manual install (Load Unpacked) &middot; Free &middot; No account required
          </p>
        </div>
      </section>

      {/* Install instructions */}
      <section className="pb-16">
        <div className="max-w-[680px] mx-auto px-6">
          <div className="bg-white/[0.02] border border-white/[0.06] rounded-2xl p-8">
            <div className="text-[10px] font-bold text-[#5eead4]/70 uppercase tracking-[0.14em] mb-5">Install in 3 steps</div>
            <div className="space-y-5">
              {[
                { n: "1", t: "Download & unzip", d: 'Click "Download Beta" above. Unzip the folder anywhere on your computer.' },
                { n: "2", t: "Open Chrome Extensions", d: 'Go to chrome://extensions - enable Developer Mode (toggle top-right).' },
                { n: "3", t: "Load Unpacked", d: 'Click "Load Unpacked" and select the unzipped signlytic-extension folder. The Signlytic icon appears in your toolbar.' },
              ].map((s) => (
                <div key={s.n} className="flex gap-4">
                  <div className="w-7 h-7 rounded-lg bg-[#0e7c6b]/15 border border-[#0e7c6b]/20 flex items-center justify-center flex-shrink-0 mt-0.5">
                    <span className="text-[11px] font-bold text-[#5eead4]">{s.n}</span>
                  </div>
                  <div>
                    <div className="text-[13px] font-semibold text-white/80 mb-0.5">{s.t}</div>
                    <div className="text-[12px] text-white/50 leading-relaxed">{s.d}</div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* Features */}
      <section className="pb-20">
        <div className="max-w-[900px] mx-auto px-6">
          <div className="grid md:grid-cols-3 gap-px bg-white/[0.04] rounded-2xl overflow-hidden border border-white/[0.04]">
            {[
              {
                num: "01",
                title: "Caption Detection",
                desc: "Automatically detects live captions from YouTube, BBC iPlayer, Netflix, Amazon Prime and more. On those video sites it falls back to the microphone when captions are off; on other sites it never uses the microphone unless you choose Microphone mode.",
              },
              {
                num: "02",
                title: "Real-Time Translation",
                desc: "Converts English captions to BSL glosses using the same translation engine powering the Signlytic AI application.",
              },
              {
                num: "03",
                title: "Signing Overlay",
                desc: "Floating panel with 2D skeleton or 3D avatar signing each gloss in sequence. Draggable, resizable, always on top.",
              },
            ].map((c) => (
              <div key={c.title} className="bg-[#0c0d12] p-7 h-full">
                <div className="text-[11px] font-bold text-white/50 tracking-wider mb-5">{c.num}</div>
                <h3 className="text-[14px] font-semibold text-white/85 mb-2">{c.title}</h3>
                <p className="text-[12px] text-white/50 leading-[1.7]">{c.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Supported platforms */}
      <section className="border-t border-white/[0.04] py-16">
        <div className="max-w-[680px] mx-auto px-6 text-center">
          <div className="text-[10px] font-bold text-white/50 uppercase tracking-[0.14em] mb-6">Supported Platforms</div>
          <div className="flex justify-center gap-6 flex-wrap">
            {["YouTube", "BBC iPlayer", "Netflix", "Amazon Prime", "All4", "Disney+"].map((p) => (
              <div key={p} className="text-[13px] text-white/50 font-medium">{p}</div>
            ))}
          </div>
        </div>
      </section>

      {/* Animation modes */}
      <section className="border-t border-white/[0.04] py-16">
        <div className="max-w-[680px] mx-auto px-6">
          <div className="text-center mb-10">
            <div className="text-[10px] font-bold text-[#5eead4]/70 uppercase tracking-[0.14em] mb-3">Rendering</div>
            <h2 className="text-[1.4rem] font-bold text-white tracking-[-0.02em]"><Signable text="Two signing modes">Two signing modes</Signable></h2>
          </div>
          <div className="grid md:grid-cols-2 gap-4">
            <div className="bg-white/[0.02] border border-white/[0.06] rounded-2xl p-6">
              <div className="w-10 h-10 rounded-xl bg-white/[0.03] border border-white/[0.06] flex items-center justify-center mb-4">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" className="text-white/50"><circle cx="12" cy="5" r="2"/><path d="M12 7v6"/><path d="M8 11l4 2 4-2"/><path d="M8 21l4-6 4 6"/></svg>
              </div>
              <h3 className="text-[14px] font-semibold text-white/80 mb-1">2D Skeleton</h3>
              <p className="text-[12px] text-white/50 leading-relaxed"><Signable text="Lightweight stick-figure animation using MediaPipe pose landmarks.">Lightweight stick-figure animation using MediaPipe pose landmarks.</Signable> Runs in browser Canvas with minimal resources.</p>
            </div>
            <div className="bg-white/[0.02] border border-white/[0.06] rounded-2xl p-6">
              <div className="w-10 h-10 rounded-xl bg-white/[0.03] border border-white/[0.06] flex items-center justify-center mb-4">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" className="text-white/50"><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/><polyline points="3.27 6.96 12 12.01 20.73 6.96"/><line x1="12" y1="22.08" x2="12" y2="12"/></svg>
              </div>
              <h3 className="text-[14px] font-semibold text-white/80 mb-1">3D Avatar</h3>
              <p className="text-[12px] text-white/50 leading-relaxed"><Signable text="Full 3D Mixamo avatar driven by pose landmarks.">Full 3D Mixamo avatar driven by pose landmarks via Three.js.</Signable> More expressive with finger-level detail.</p>
            </div>
          </div>
        </div>
      </section>

      {/* Desktop app - given the same weight as the extension hero above.
          scroll-mt keeps the heading clear of the sticky nav when linked to
          from the home page as /extension#desktop. */}
      <section id="desktop" className="border-t border-white/[0.04] py-20 md:py-28 scroll-mt-20">
        <div className="max-w-[820px] mx-auto px-6 text-center">
          <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-[#0e7c6b]/10 border border-[#0e7c6b]/20 mb-8">
            <span className="w-1.5 h-1.5 rounded-full bg-[#5eead4] shadow-[0_0_6px_rgba(94,234,212,0.7)] animate-pulse" />
            <span className="text-[11px] font-semibold text-[#5eead4] tracking-wide uppercase">Desktop Beta</span>
          </div>

          {/* Icon */}
          <div className="w-16 h-16 rounded-2xl bg-white/[0.03] border border-white/[0.06] flex items-center justify-center mx-auto mb-8">
            <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#5eead4" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
              <rect x="2" y="3" width="20" height="14" rx="2"/>
              <path d="M8 21h8"/>
              <path d="M12 17v4"/>
            </svg>
          </div>

          <h2 className="text-[clamp(1.8rem,4.5vw,2.8rem)] font-bold text-white leading-[1.1] tracking-[-0.03em] mb-5">
            <Signable text="BSL signing beyond the browser">
              BSL signing
              <br />
              <span className="text-[#5eead4]">beyond the browser</span>
            </Signable>
          </h2>

          <p className="text-white/55 text-[16px] leading-relaxed max-w-lg mx-auto mb-10">
            <Signable text="The desktop app signs what your whole computer is saying, not just your browser tabs.">
              The desktop app signs what your whole computer is saying, not just your browser tabs.
            </Signable>{" "}
            <Signable text="It reads Windows Live Captions, or listens directly on a Mac, so it works with video calls and desktop apps.">
              It reads Windows Live Captions, or listens directly on a Mac, so it works with video calls and desktop apps.
            </Signable>
          </p>

          {/* How it works */}
          <div className="flex items-center justify-center gap-2 mb-12 text-[12px] text-white/50 flex-wrap">
            <span className="px-3 py-1.5 bg-white/[0.03] border border-white/[0.06] rounded-lg">Any app audio</span>
            <span>&#8594;</span>
            <span className="px-3 py-1.5 bg-white/[0.03] border border-white/[0.06] rounded-lg">Live Captions or Mac speech</span>
            <span>&#8594;</span>
            <span className="px-3 py-1.5 bg-[#0e7c6b]/10 border border-[#0e7c6b]/20 rounded-lg text-[#5eead4]">BSL signing avatar</span>
          </div>

          {/* Download CTA */}
          <div className="flex flex-col sm:flex-row items-center justify-center gap-3 mb-6">
            <a
              href={DESKTOP_WINDOWS_URL}
              className="inline-flex items-center gap-2.5 bg-[#0e7c6b] hover:bg-[#0e7c6b]/90 text-white font-semibold px-7 py-3 rounded-xl text-[14px] transition-all hover:-translate-y-0.5 hover:shadow-[0_0_30px_rgba(14,124,107,0.35)]"
            >
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
              Download for Windows
            </a>
            <a
              href={DESKTOP_MAC_URL}
              className="inline-flex items-center gap-2.5 border border-[#0e7c6b]/40 hover:border-[#0e7c6b] text-[#5eead4] font-semibold px-7 py-3 rounded-xl text-[14px] transition-all hover:-translate-y-0.5 hover:bg-[#0e7c6b]/10"
            >
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
              Download for Mac
            </a>
          </div>

          <p className="text-[11px] text-white/50 leading-relaxed max-w-md mx-auto">
            Windows 11 with Live Captions &middot; unsigned installer, choose More info then Run anyway
            <br />
            macOS 13 or newer, Apple silicon and Intel &middot; not notarised, so the first time choose Open Anyway in System Settings, Privacy and Security
            <br />
            Both free. Windows is on 0.3.12; the Mac build is on 0.3.11, which does not yet
            have the 0.3.12 security update and fixes, because it has to be rebuilt on a Mac.
          </p>
        </div>
      </section>

      {/* Feedback CTA */}
      <section className="border-t border-white/[0.04] py-16">
        <div className="max-w-[480px] mx-auto px-6 text-center">
          <h2 className="text-[1.2rem] font-bold text-white/85 mb-3 tracking-[-0.01em]"><Signable text="Tried it? Share your feedback">Tried it? Share your feedback</Signable></h2>
          <p className="text-[13px] text-white/50 mb-6"><Signable text="This is an early beta. Your feedback shapes what gets built next.">This is an early beta - your feedback shapes what gets built next.</Signable></p>
          <a
            href="https://forms.gle/oTy7Bi414fuThFc1A"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-2 bg-white text-[#08090d] font-semibold px-6 py-2.5 rounded-xl text-[13px] hover:shadow-[0_0_30px_rgba(255,255,255,0.06)] transition-all hover:-translate-y-0.5"
          >
            Share feedback
            <span>&#8599;</span>
          </a>
        </div>
      </section>
      </main>

      {/* Footer */}
      <footer className="border-t border-white/[0.04] py-8">
        <div className="max-w-[1120px] mx-auto px-6 text-center">
          <a href="/" className="inline-flex items-center gap-2 mb-3">
            <div className="w-5 h-5 rounded-[5px] bg-[#0e7c6b] flex items-center justify-center">
              <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="white" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>
            </div>
            <span className="text-[13px] font-semibold text-white/60">Signlytic AI</span>
          </a>
          <div className="flex justify-center gap-6 text-[11px] text-white/50 mb-3">
            <a href="/" className="hover:text-white/80 transition-colors">Home</a>
            <a href="/demo" className="hover:text-white/80 transition-colors">Demo</a>
            <a
              href={SPONSOR_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-white/80 transition-colors"
            >
              Sponsor
            </a>
          </div>
          <p className="text-white/50 text-[11px]">Independent Robotics &amp; AI Systems Engineer &middot; v2.0 &middot; March 2026</p>
        </div>
      </footer>

      <style jsx global>{`
        @import url("https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800&display=swap");
        html { scroll-behavior: smooth; }
        body { font-family: "Outfit", system-ui, -apple-system, sans-serif; background: #08090d; color: #e8eaed; }
        ::selection { background: rgba(14,124,107,0.3); color: #fff; }
      `}</style>
    </div>
  );
}

