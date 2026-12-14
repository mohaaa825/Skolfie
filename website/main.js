// Skolfie website behaviour: menu, app link and email from config.js,
// the example tabs, the pilot form, the Stockholm clock and gentle reveals.
(function () {
  "use strict";
  var doc = document.documentElement;
  doc.classList.add("js");
  var cfg = window.SKOLFIE_CONFIG || {};

  function safeHttpUrl(value) {
    if (!value) return "";
    try {
      var u = new URL(String(value), window.location.href);
      return u.protocol === "https:" || u.protocol === "http:" ? u.href : "";
    } catch (e) {
      return "";
    }
  }

  // "Open the checker" buttons only show once config.js has an app link.
  var appUrl = safeHttpUrl(cfg.appUrl);
  document.querySelectorAll(".js-app").forEach(function (a) {
    if (appUrl) {
      a.href = appUrl;
      a.target = "_blank";
      a.rel = "noopener";
      a.hidden = false;
    } else {
      a.hidden = true;
    }
  });

  var email = String(cfg.contactEmail || "").trim();
  var hasEmail = /^[^\s@<>"]+@[^\s@<>"]+\.[^\s@<>"]+$/.test(email);
  document.querySelectorAll(".js-email").forEach(function (el) {
    if (hasEmail) {
      var a = document.createElement("a");
      a.href = "mailto:" + email;
      a.textContent = email;
      el.replaceChildren(a);
    }
  });

  document.querySelectorAll(".js-year").forEach(function (el) {
    el.textContent = String(new Date().getFullYear());
  });

  // Mark the current page in the menu.
  var here = (location.pathname.split("/").pop() || "index.html").toLowerCase();
  document.querySelectorAll(".nav__links a:not(.pill)").forEach(function (a) {
    if ((a.getAttribute("href") || "").toLowerCase() === here) a.setAttribute("aria-current", "page");
  });

  // Header border once the page scrolls.
  var nav = document.querySelector(".nav");
  if (nav) {
    var onScroll = function () { nav.classList.toggle("is-scrolled", window.scrollY > 8); };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  // Mobile menu.
  var toggle = document.querySelector(".nav__toggle");
  var links = document.getElementById("nav-links");
  if (toggle && links) {
    var setMenu = function (open) {
      toggle.setAttribute("aria-expanded", String(open));
      toggle.textContent = open ? "Close" : "Menu";
      links.classList.toggle("is-open", open);
    };
    var isOpen = function () { return toggle.getAttribute("aria-expanded") === "true"; };
    toggle.addEventListener("click", function () { setMenu(!isOpen()); });
    links.addEventListener("click", function (e) { if (e.target.closest("a")) setMenu(false); });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && isOpen()) { setMenu(false); toggle.focus(); }
    });
    document.addEventListener("click", function (e) {
      if (isOpen() && !links.contains(e.target) && e.target !== toggle) setMenu(false);
    });
  }

  // Tabs (the example texts). Arrow keys move between tabs.
  document.querySelectorAll('[role="tablist"]').forEach(function (list) {
    var tabs = Array.prototype.slice.call(list.querySelectorAll('[role="tab"]'));
    function select(tab, focus) {
      tabs.forEach(function (t) {
        var on = t === tab;
        t.setAttribute("aria-selected", String(on));
        t.tabIndex = on ? 0 : -1;
        var panel = document.getElementById(t.getAttribute("aria-controls"));
        if (panel) panel.hidden = !on;
      });
      if (focus) tab.focus();
    }
    tabs.forEach(function (tab, i) {
      tab.addEventListener("click", function () { select(tab, false); });
      tab.addEventListener("keydown", function (e) {
        var next = null;
        if (e.key === "ArrowRight") next = tabs[(i + 1) % tabs.length];
        if (e.key === "ArrowLeft") next = tabs[(i - 1 + tabs.length) % tabs.length];
        if (e.key === "Home") next = tabs[0];
        if (e.key === "End") next = tabs[tabs.length - 1];
        if (next) { e.preventDefault(); select(next, true); }
      });
    });
  });

  // Stockholm clock in the footer.
  var clocks = document.querySelectorAll(".js-clock");
  if (clocks.length) {
    var tick = function () {
      var t;
      try {
        t = new Intl.DateTimeFormat("sv-SE", { hour: "2-digit", minute: "2-digit", timeZone: "Europe/Stockholm" }).format(new Date());
      } catch (e) { return; }
      clocks.forEach(function (c) { c.textContent = t; });
    };
    tick();
    setInterval(tick, 30000);
  }

  // Reveal blocks as they scroll in (CSS skips this for reduced motion).
  var reveals = document.querySelectorAll(".reveal");
  if ("IntersectionObserver" in window) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (en.isIntersecting) { en.target.classList.add("in"); io.unobserve(en.target); }
      });
    }, { rootMargin: "0px 0px -8% 0px" });
    reveals.forEach(function (el) { io.observe(el); });
  } else {
    reveals.forEach(function (el) { el.classList.add("in"); });
  }

  // Film clips: play only while on screen, never for reduced motion, and
  // let visitors pause all motion (remembered on this device).
  var clips = Array.prototype.slice.call(document.querySelectorAll("video.bg, .film video"));
  var motionButtons = document.querySelectorAll(".js-motion");
  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var paused = false;
  try { paused = localStorage.getItem("skolfie-motion") === "off"; } catch (e) { /* private mode */ }
  if (reduce) doc.classList.add("no-motion");
  var visible = new Set();
  function sync() {
    clips.forEach(function (v) {
      if (!reduce && !paused && visible.has(v)) {
        var p = v.play();
        if (p && p.catch) p.catch(function () {});
      } else if (!v.paused) {
        v.pause();
      }
    });
    motionButtons.forEach(function (b) {
      b.setAttribute("aria-pressed", String(paused));
      b.textContent = paused ? "Play motion" : "Pause motion";
    });
  }
  motionButtons.forEach(function (b) {
    b.addEventListener("click", function () {
      paused = !paused;
      try { localStorage.setItem("skolfie-motion", paused ? "off" : "on"); } catch (e) { /* ignore */ }
      sync();
    });
  });
  if (clips.length && !reduce) {
    if ("IntersectionObserver" in window) {
      var vio = new IntersectionObserver(function (entries) {
        entries.forEach(function (en) {
          if (en.isIntersecting) visible.add(en.target); else visible.delete(en.target);
        });
        sync();
      }, { rootMargin: "200px 0px" });
      clips.forEach(function (v) { vio.observe(v); });
    } else {
      clips.forEach(function (v) { visible.add(v); });
    }
    document.addEventListener("visibilitychange", function () {
      if (document.hidden) clips.forEach(function (v) { v.pause(); }); else sync();
    });
  }
  sync();

  // ---------- Home: demo checker ----------
  var motionOK = !(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  function wait(ms) { return new Promise(function (r) { setTimeout(r, motionOK ? ms : 0); }); }
  function el(tag, cls, html) { var e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; }
  function words(t) { var m = String(t).trim().match(/\S+/g); return m ? m.length : 0; }

  var ck = document.getElementById("checker");
  var dataEl = document.getElementById("ck-samples");
  if (ck && dataEl) {
    var S = JSON.parse(dataEl.textContent);
    var ta = document.getElementById("ck-text");
    var goBtn = document.getElementById("ck-go");
    var reset = document.getElementById("ck-reset");
    var inputBox = ck.querySelector(".checker__input");
    var result = ck.querySelector(".checker__result");
    var docMeta = ck.querySelector(".checker__doc small");
    var docText = ck.querySelector(".checker__text");
    var docBox = ck.querySelector(".checker__doc");
    var side = ck.querySelector(".checker__side");
    var count = ck.querySelector(".checker__count");
    var current = null; // sample key, or null for the visitor's own text
    var plain = function (html) { var d = el("div", null, html); return d.textContent; };
    var sampleText = function (k) { return S[k].paras.map(plain).join("\n\n"); };
    var updateCount = function () {
      var n = words(ta.value);
      count.textContent = n + (n === 1 ? " word" : " words") + (n > 0 && n < 30 ? " · at least 30 needed" : n >= 30 && n < 150 ? " · under 150: comes with a warning" : "");
    };
    ta.addEventListener("input", function () { current = null; updateCount(); });
    ck.querySelectorAll(".ex").forEach(function (b) {
      b.addEventListener("click", function () {
        current = b.getAttribute("data-sample");
        ta.value = sampleText(current);
        updateCount();
        count.textContent = "Excerpt of a made-up text";
        run();
      });
    });
    var busy = false;
    function showInput() {
      ck.setAttribute("data-state", "input");
      result.hidden = true; inputBox.hidden = false; reset.hidden = true; goBtn.parentNode.hidden = false;
      ta.focus();
    }
    reset.addEventListener("click", function () { ta.value = ""; current = null; updateCount(); showInput(); });
    goBtn.addEventListener("click", function () {
      if (!ta.value.trim()) { ta.focus(); count.textContent = "Paste a text or pick an example first."; return; }
      if (current && ta.value !== sampleText(current)) current = null;
      run();
    });

    function run() {
      if (busy) return;
      busy = true;
      var k = current;
      ck.setAttribute("data-state", "reading");
      inputBox.hidden = true; result.hidden = false; goBtn.parentNode.hidden = true; reset.hidden = true;
      docMeta.textContent = k ? S[k].meta : "Your text · " + words(ta.value) + " words";
      docText.replaceChildren();
      if (k) {
        S[k].paras.forEach(function (p) { docText.appendChild(el("p", null, p.replace(/<mark>/g, '<mark class="mk">'))); });
      } else {
        ta.value.split(/\n\s*\n/).forEach(function (p) { if (p.trim()) { var e = el("p"); e.textContent = p.trim(); docText.appendChild(e); } });
      }
      docBox.scrollTop = 0;
      side.innerHTML = '<h3>Reading…</h3><span class="skel"></span><span class="skel s"></span><span class="skel"></span><span class="skel s"></span>';
      docBox.classList.add("is-reading");
      wait(1500).then(function () {
        docBox.classList.remove("is-reading");
        var marks = docText.querySelectorAll("mark.mk");
        var chain = Promise.resolve();
        marks.forEach(function (m) { chain = chain.then(function () { m.classList.add("on"); return wait(320); }); });
        return chain;
      }).then(function () {
        side.replaceChildren();
        if (k) {
          side.appendChild(el("h3", "rise", "Skolfie’s reading"));
          var c = el("div", "pop", S[k].chip); side.appendChild(c.firstChild); 
          side.lastChild.classList.add("pop");
          S[k].reasons.forEach(function (r, i) {
            var d = el("div", "rs rise", "<b></b>"); d.firstChild.textContent = r[0]; d.appendChild(document.createTextNode(r[1]));
            d.style.animationDelay = (motionOK ? 0.15 * (i + 1) : 0) + "s"; side.appendChild(d);
          });
          var nx = el("div", "rs rise", "<b>Next step</b>"); nx.appendChild(document.createTextNode(S[k].next));
          nx.style.animationDelay = (motionOK ? 0.15 * (S[k].reasons.length + 1) : 0) + "s"; side.appendChild(nx);
        } else {
          side.appendChild(el("h3", "rise", "Demo only"));
          side.appendChild(el("p", "rise", "This page can’t read your own text yet. It shows made-up examples, and the live checker opens for pilot schools first."));
          var a = el("a", "pill small rise", "Join the pilot"); a.href = "contact.html"; side.appendChild(a);
        }
        ck.setAttribute("data-state", "done");
        reset.hidden = false;
        busy = false;
      });
    }
    updateCount();
  }

  // ---------- Home: fold-out explainer ----------
  var fold = document.querySelector(".fold");
  if (fold) {
    var panes = Array.prototype.slice.call(fold.querySelectorAll(".fold__p"));
    var openPane = function (i, focus) {
      panes.forEach(function (p) {
        var on = p.getAttribute("data-i") === String(i);
        p.classList.toggle("is-open", on);
        p.querySelector(".fold__tab").setAttribute("aria-expanded", String(on));
        p.querySelector(".fold__c").hidden = !on;
        if (on && focus) { var h = p.querySelector(".fold__text h3"); h.tabIndex = -1; h.focus(); }
      });
      clips = Array.prototype.slice.call(document.querySelectorAll("video.bg, .film video"));
      sync();
    };
    panes.forEach(function (p) {
      p.querySelector(".fold__tab").addEventListener("click", function () { openPane(p.getAttribute("data-i"), true); });
      var n = p.querySelector(".fold__next");
      if (n) n.addEventListener("click", function () { openPane(n.getAttribute("data-next"), true); });
    });
  }

  // ---------- Home: animate cards as they come into view ----------
  var anims = document.querySelectorAll(".anim");
  if ("IntersectionObserver" in window && motionOK) {
    var aio = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) { if (en.isIntersecting) { en.target.classList.add("in"); aio.unobserve(en.target); } });
    }, { rootMargin: "0px 0px -12% 0px" });
    anims.forEach(function (a, i) { a.style.transitionDelay = ""; aio.observe(a); });
  } else {
    anims.forEach(function (a) { a.classList.add("in"); });
  }

  // ---------- Home: step-by-step demo that plays itself ----------
  var stepper = document.getElementById("stepper");
  if (stepper) {
    var app = stepper.querySelector(".mini--app");
    var stepItems = Array.prototype.slice.call(stepper.querySelectorAll(".step"));
    var typeEl = stepper.querySelector(".type");
    var full = typeEl.textContent;
    var countEl = stepper.querySelector(".count");
    var STEP_MS = 5200, timer = null, typer = null, counter = null, playing = false, now = 1;
    stepper.style.setProperty("--step-ms", STEP_MS + "ms");
    function show(n) {
      now = n;
      app.setAttribute("data-step", String(n));
      stepItems.forEach(function (li, i) {
        var on = i + 1 === n;
        li.classList.toggle("is-on", on);
        li.querySelector("button").setAttribute("aria-expanded", String(on));
        var bar = li.querySelector(".step__bar i"); if (bar) { bar.style.animation = "none"; void bar.offsetWidth; bar.style.animation = ""; }
      });
      clearInterval(typer); clearInterval(counter);
      if (n === 1 && motionOK) {
        var i = 0; typeEl.textContent = "";
        typer = setInterval(function () { i += 2; typeEl.textContent = full.slice(0, i); if (i >= full.length) clearInterval(typer); }, 35);
      } else { typeEl.textContent = full; }
      if (n === 2) {
        var c = 1; countEl.textContent = "1";
        counter = setInterval(function () { c = Math.min(5, c + 1); countEl.textContent = String(c); if (c === 5) clearInterval(counter); }, motionOK ? 650 : 1);
      }
    }
    function schedule() {
      clearTimeout(timer);
      if (playing) timer = setTimeout(function () { show(now % 4 + 1); schedule(); }, STEP_MS);
    }
    stepItems.forEach(function (li, i) {
      li.querySelector("button").addEventListener("click", function () {
        playing = false; stepper.classList.remove("is-playing"); clearTimeout(timer); show(i + 1);
      });
    });
    if ("IntersectionObserver" in window && motionOK) {
      var sio = new IntersectionObserver(function (entries) {
        entries.forEach(function (en) {
          if (en.isIntersecting && !stepper.dataset.touched) { playing = true; stepper.classList.add("is-playing"); show(now); schedule(); }
          else if (!en.isIntersecting) { playing = false; stepper.classList.remove("is-playing"); clearTimeout(timer); }
        });
      }, { threshold: .35 });
      sio.observe(stepper);
      stepper.addEventListener("click", function () { stepper.dataset.touched = "1"; });
    }
    show(1);
  }

  // Pilot form: nothing is sent to a server. It opens an email to Skolfie,
  // or, before an address is set in config.js, shows the text to copy.
  var form = document.getElementById("pilot-form");
  if (form) {
    var out = document.getElementById("pilot-out");
    var outText = document.getElementById("pilot-text");
    var outMsg = document.getElementById("pilot-msg");
    var copyBtn = document.getElementById("pilot-copy");
    var submit = form.querySelector('button[type="submit"]');
    if (!hasEmail && submit) submit.textContent = "Prepare my request";

    var labels = {
      name: "Name", role: "Role", school: "School", municipality: "Municipality",
      email: "Email", teachers: "Teachers who would take part", message: "Message",
    };

    function setError(field, text) {
      var input = form.elements[field];
      var err = document.getElementById(field + "-err");
      if (input) input.setAttribute("aria-invalid", text ? "true" : "false");
      if (err) err.textContent = text;
    }

    form.addEventListener("submit", function (e) {
      e.preventDefault();
      var v = {};
      Object.keys(labels).forEach(function (k) {
        var el = form.elements[k];
        v[k] = el ? String(el.value || "").trim() : "";
      });
      var firstBad = null;
      [["name", "Please write your name."], ["school", "Please write the name of your school."]].forEach(function (p) {
        var bad = !v[p[0]];
        setError(p[0], bad ? p[1] : "");
        if (bad && !firstBad) firstBad = p[0];
      });
      var emailOk = /^[^\s@<>"]+@[^\s@<>"]+\.[^\s@<>"]+$/.test(v.email);
      setError("email", emailOk ? "" : "Please write an email address we can reply to.");
      if (!emailOk && !firstBad) firstBad = "email";
      var consent = form.elements.consent;
      setError("consent", consent && consent.checked ? "" : "Please tick the box so we may reply to you.");
      if (consent && !consent.checked && !firstBad) firstBad = "consent";
      if (firstBad) { form.elements[firstBad].focus(); return; }

      var lines = ["Founding-school pilot: interest", ""];
      Object.keys(labels).forEach(function (k) { if (v[k]) lines.push(labels[k] + ": " + v[k]); });
      var body = lines.join("\n");
      var subject = "Skolfie pilot: " + v.school;

      outText.textContent = body;
      out.hidden = false;
      if (hasEmail) {
        outMsg.textContent = "Your email app should open with this message. If it doesn't, copy the text and send it to " + email + ".";
        window.location.href = "mailto:" + email + "?subject=" + encodeURIComponent(subject) + "&body=" + encodeURIComponent(body);
      } else {
        outMsg.textContent = "Our email address isn't on this page yet, so nothing has been sent. Copy the text and keep it until the address appears here.";
      }
      out.focus();
    });

    if (copyBtn) {
      copyBtn.addEventListener("click", function () {
        var text = outText.textContent;
        var done = function () { copyBtn.textContent = "Copied"; setTimeout(function () { copyBtn.textContent = "Copy text"; }, 2000); };
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(text).then(done, function () {});
        } else {
          var r = document.createRange();
          r.selectNodeContents(outText);
          var s = window.getSelection();
          s.removeAllRanges();
          s.addRange(r);
        }
      });
    }
  }
})();
