(function () {
  "use strict";
  var doc = document.documentElement;
  doc.classList.add("js");
  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ---- navigation border after scrolling ---------------------------------------------------------------------
  var nav = document.querySelector(".nav");
  function onScroll() { if (nav) nav.classList.toggle("scrolled", window.scrollY > 8); }
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // ---- reveal on scroll, bar fills ------------------------------------------------------------------------------
  function fill(el) {
    el.querySelectorAll(".fill[data-w]").forEach(function (f) { f.style.width = f.getAttribute("data-w") + "%"; });
  }
  var items = document.querySelectorAll(".reveal");
  if (reduce || !("IntersectionObserver" in window)) {
    items.forEach(function (el) { el.classList.add("in"); fill(el); });
  } else {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) { e.target.classList.add("in"); fill(e.target); io.unobserve(e.target); }
      });
    }, { threshold: 0.15 });
    items.forEach(function (el) { io.observe(el); });
  }

  // ---- copy buttons -----------------------------------------------------------------------------------------------
  document.querySelectorAll(".copy").forEach(function (b) {
    b.addEventListener("click", function () {
      var pre = b.parentElement.querySelector("pre");
      var text = Array.prototype.map.call(pre.querySelectorAll(".line"), function (l) { return l.getAttribute("data-cmd"); })
        .filter(Boolean).join("\n");
      var done = function () {
        var t = b.textContent; b.textContent = b.getAttribute("data-done") || "Copied";
        setTimeout(function () { b.textContent = t; }, 1600);
      };
      if (navigator.clipboard) navigator.clipboard.writeText(text).then(done, function () {});
    });
  });

  // ---- hero: 64 x 64 = 4096 independent worlds on a tilted plane --------------------------------------------------
  var cv = document.getElementById("worlds");
  if (!cv || !cv.getContext) return;
  var ctx = cv.getContext("2d");
  var N = 64, W = 0, H = 0, dpr = 1, running = true, t0 = performance.now();
  var phase = new Float32Array(N * N), freq = new Float32Array(N * N);
  for (var k = 0; k < N * N; k++) { phase[k] = Math.random() * Math.PI * 2; freq[k] = 0.6 + Math.random() * 1.4; }

  function resize() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    W = cv.clientWidth; H = cv.clientHeight;
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function frame(now) {
    var t = (now - t0) / 1000;
    ctx.clearRect(0, 0, W, H);
    // a floor of worlds receding to a horizon: depth d from near (1.2) to far (4.2), camera 1.0 above the floor
    var f = H * 0.5, cx = W / 2, horizon = H * 0.42, span = 2.2 * W / H;
    for (var j = 0; j < N; j++) {
      var d = 1.2 + 3.0 * j / (N - 1);
      var fade = 1 - j / (N - 1);
      for (var i = 0; i < N; i++) {
        var id = j * N + i;
        // each world: its own gait-like hop, plus a slow wave travelling across the batch
        var gait = Math.max(0, Math.sin(t * freq[id] * 2.2 + phase[id]));
        var wave = 0.5 + 0.5 * Math.sin(t * 0.9 - j * 0.12 - i * 0.05);
        var Y = 0.10 * gait * gait + 0.04 * wave;
        var X = ((i - (N - 1) / 2) / ((N - 1) / 2)) * span;
        var px = cx + X * f / d, py = horizon + (1.0 - Y) * f / d;
        if (px < -4 || px > W + 4 || py > H + 4) continue;
        var a = (0.18 + 0.7 * gait * gait + 0.12 * wave) * (0.15 + 0.85 * fade);
        var mix = i / (N - 1);
        var r = Math.round(100 + 91 * mix), g = Math.round(210 - 120 * mix), b = Math.round(255 - 13 * mix);
        var s = Math.max(1, 3.4 / d * H / 720);
        ctx.fillStyle = "rgba(" + r + "," + g + "," + b + "," + Math.min(1, a).toFixed(3) + ")";
        ctx.fillRect(px - s / 2, py - s / 2, s, s);
      }
    }
    if (running && !reduce) requestAnimationFrame(frame);
  }

  resize();
  window.addEventListener("resize", function () { resize(); if (reduce) frame(performance.now()); });
  if ("IntersectionObserver" in window && !reduce) {
    new IntersectionObserver(function (e) {
      var vis = e[0].isIntersecting;
      if (vis && !running) { running = true; requestAnimationFrame(frame); }
      running = vis;
    }).observe(cv);
  }
  requestAnimationFrame(frame);
})();
