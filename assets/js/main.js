/* Project page script: gripper widget, calibration chart, copy buttons, lightbox, nav highlight.
   Vanilla JS, no dependencies. */
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";
  var reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function el(tag, attrs, parent) {
    var e = document.createElementNS(NS, tag);
    if (attrs) for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function fmt(x, d) { return (Math.round(x * Math.pow(10, d)) / Math.pow(10, d)).toFixed(d); }

  /* =====================================================================
     1. Passive gripper kinematics (mirrors src/avm/gripper_geom.py, mm)
     Clamp frame C: origin on the slider axis at the height of the arm pivots, y lateral, z up.
     ===================================================================== */
  var G = {
    PIVOT_Y: 46.0, L1: 140.0, S_GRIP: 63.0, S_MAX: 72.0,
    SLOT_Y: [70.0, 102.0], PIN_D: 5.0,
    SADDLE_BELOW_PIN: 97.0, SADDLE_R: 45.0, SADDLE_CHORD: 46.0, PIPE_R: 45.0,
    // right-arm jaw centre-line in the GRIPPED pose, relative to its pivot (y, z); left arm is mirrored
    JAW_CLOSED: [[0.0, 0.0], [6.0, -45.0], [16.0, -80.0], [-3.0, -112.0]],
    JAW_PAD_INSET: [-2.0, 3.0],
    BRACKET: { top_z: 120.0, top_half_w: 30.0, bottom_z: -6.0, bottom_half_w: 56.0 },
    TUBE20: { z0: 120.0, z1: 235.0, d: 20.0 },
    STEM16: { d: 16.0 },
    MOUNT: { z0: 195.0, z1: 280.0, half_w: 72.0, hole_z: 257.0, hole_y: 50.0, hole_d: 16.0 },
    WING: { half_span: 104.0, z_bottom: -10.0, z_top: 40.0 },
    SLIDER_BAR: { half_w: 21.0 },
    ARM_W: 14.0,
    // Drawing only (not part of the kinematic model): knee of the bent upper link, read off the CAD drawing,
    // in the gripped pose as (distance along pivot->pin chord, offset normal to it), mm.
    KNEE_UV: [72.0, 33.0],
    PAD_R: 5.0
  };

  function armAngle(s) { return Math.asin(Math.max(-1, Math.min(1, s / G.L1))); }       // sin(phi) = s / L1
  function pinY(s) { return G.L1 * Math.cos(armAngle(s)) - G.PIVOT_Y; }                 // |y| of slot pin
  function pipeCentreZ(s) { return s - G.SADDLE_BELOW_PIN - G.PIPE_R; }                   // pipe under the saddle
  var PHI_G = armAngle(G.S_GRIP);

  // rigid rotation of a gripped-pose point (relative to the right pivot) to slider position s, mapped to clamp frame
  function armPoint(p, s, side) {
    var d = armAngle(s) - PHI_G, c = Math.cos(-d), sn = Math.sin(-d);
    var yr = c * p[0] - sn * p[1], zr = sn * p[0] + c * p[1];
    return [side * (G.PIVOT_Y + yr), zr];
  }
  function jawPoints(s, side) { return G.JAW_CLOSED.map(function (p) { return armPoint(p, s, side || 1); }); }

  // gripped-pose local points of the upper link
  var PIN_LOCAL = [-G.L1 * Math.cos(PHI_G), G.L1 * Math.sin(PHI_G)];
  var KNEE_LOCAL = (function () {
    var u = [-Math.cos(PHI_G), Math.sin(PHI_G)], n = [Math.sin(PHI_G), Math.cos(PHI_G)];
    return [G.KNEE_UV[0] * u[0] + G.KNEE_UV[1] * n[0], G.KNEE_UV[0] * u[1] + G.KNEE_UV[1] * n[1]];
  })();
  var tip = G.JAW_CLOSED[G.JAW_CLOSED.length - 1];
  var PAD_LOCAL = [tip[0] + G.JAW_PAD_INSET[0], tip[1] + G.JAW_PAD_INSET[1]];

  function armGeometry(s, side) {
    return {
      pin: armPoint(PIN_LOCAL, s, side),
      knee: armPoint(KNEE_LOCAL, s, side),
      jaw: jawPoints(s, side),
      pad: armPoint(PAD_LOCAL, s, side)
    };
  }
  // exposed for testing against the Python reference
  window.AVM_GRIPPER = { G: G, armAngle: armAngle, pinY: pinY, jawPoints: jawPoints, pipeCentreZ: pipeCentreZ, armGeometry: armGeometry };

  /* ---------- drawing ---------- */
  // clamp-frame (y, z) -> SVG (x, y). The whole clamp group is translated by +s (down) so the pipe stays fixed.
  function X(p) { return fmt(p[0], 2); }
  function Y(p) { return fmt(-p[1], 2); }
  function pts(list) { return list.map(function (p) { return X(p) + "," + Y(p); }).join(" "); }
  function pathOf(list) { return "M" + list.map(function (p) { return X(p) + " " + Y(p); }).join(" L"); }

  function initGripper() {
    var svg = document.getElementById("gripper-svg");
    var input = document.getElementById("g-s");
    if (!svg || !input) return;

    // background grid (10 mm minor)
    var bg = el("g", { "aria-hidden": "true" }, svg);
    for (var gx = -160; gx <= 160; gx += 20) el("line", { x1: gx, y1: -298, x2: gx, y2: 202, "class": "bg-grid" }, bg);
    for (var gy = -280; gy <= 200; gy += 20) el("line", { x1: -165, y1: gy, x2: 165, y2: gy, "class": "bg-grid" }, bg);

    // pipe (fixed in the world: centre at clamp z = s - 142, world z = -142)
    var pc = -(0 - G.SADDLE_BELOW_PIN - G.PIPE_R); // svg y of pipe centre = 142
    el("circle", { cx: 0, cy: pc, r: G.PIPE_R, "class": "pipe" }, svg);
    el("circle", { cx: 0, cy: pc, r: G.PIPE_R - 5, "class": "pipe-in" }, svg);
    var pl = el("text", { x: 0, y: pc + 4, "text-anchor": "middle", "class": "lbl" }, svg); pl.textContent = "Ø90 pipe";

    var world = el("g", {}, svg);        // translated by s

    // slider: stem, wing with slots, lattice bar, saddle (drawn in slider-local coords, z relative to pin line)
    var slider = el("g", {}, world);
    el("rect", { x: -G.STEM16.d / 2, y: -200, width: G.STEM16.d, height: 200, "class": "cf" }, slider);
    var W = G.WING;
    el("path", { "class": "white", d: "M" + (-W.half_span + 6) + " " + (-W.z_bottom) +
      " L" + (W.half_span - 6) + " " + (-W.z_bottom) + " Q" + W.half_span + " " + (-W.z_bottom) + " " + W.half_span + " " + (-W.z_bottom - 6) +
      " L" + W.half_span + " -4 Q" + W.half_span + " -9 " + (W.half_span - 6) + " -11" +
      " L34 " + (-W.z_top) + " L-34 " + (-W.z_top) +
      " L" + (-W.half_span + 6) + " -11 Q" + (-W.half_span) + " -9 " + (-W.half_span) + " -4" +
      " L" + (-W.half_span) + " " + (-W.z_bottom - 6) + " Q" + (-W.half_span) + " " + (-W.z_bottom) + " " + (-W.half_span + 6) + " " + (-W.z_bottom) + " Z" }, slider);
    el("path", { "class": "white-cut", d: "M-58 -6 L-30 -30 L-20 -6 Z M58 -6 L30 -30 L20 -6 Z" }, slider);
    var slotH = G.PIN_D + 2;
    [-1, 1].forEach(function (sd) {
      var x0 = sd > 0 ? G.SLOT_Y[0] - slotH / 2 : -G.SLOT_Y[1] - slotH / 2;
      el("rect", { x: x0, y: -slotH / 2, width: G.SLOT_Y[1] - G.SLOT_Y[0] + slotH, height: slotH, rx: slotH / 2, "class": "slot" }, slider);
    });
    var bw = G.SLIDER_BAR.half_w;
    el("rect", { x: -bw, y: 10, width: 2 * bw, height: 70, "class": "white" }, slider);
    var lat = "";
    for (var k = 0; k < 4; k++) { var a = 12 + k * 17, b = a + 17; lat += "M" + (-bw + 4) + " " + a + " L" + (bw - 4) + " " + b + " M" + (bw - 4) + " " + a + " L" + (-bw + 4) + " " + b + " "; }
    el("path", { d: lat, "class": "white-cut" }, slider);
    // saddle block with concave R45 seat; apex 97 mm below the pin line, chord 46 mm
    var hc = G.SADDLE_CHORD / 2, edgeZ = -G.SADDLE_BELOW_PIN - G.SADDLE_R + Math.sqrt(G.SADDLE_R * G.SADDLE_R - hc * hc);
    el("path", { "class": "white", d: "M" + (-hc) + " 80 L" + hc + " 80 L" + hc + " " + fmt(-edgeZ, 2) +
      " A" + G.SADDLE_R + " " + G.SADDLE_R + " 0 0 0 " + (-hc) + " " + fmt(-edgeZ, 2) + " Z" }, slider);

    // crossed arms drawn above the slider so the pin-in-slot linkage stays readable
    var armL = el("g", { "class": "arm-back" }, world);
    var armLo = el("path", { "class": "arm-outline" }, armL), armLf = el("path", { "class": "arm-fill" }, armL);
    var padL = el("circle", { r: G.PAD_R, "class": "pad" }, armL);
    var armR = el("g", {}, world);
    var armRo = el("path", { "class": "arm-outline" }, armR), armRf = el("path", { "class": "arm-fill" }, armR);
    var padR = el("circle", { r: G.PAD_R, "class": "pad" }, armR);

    // fixed body: bracket, Ø20 tube, mount
    var B = G.BRACKET;
    el("path", { "class": "alu", d: "M" + (-B.top_half_w) + " " + (-B.top_z) + " L" + B.top_half_w + " " + (-B.top_z) +
      " L" + B.bottom_half_w + " " + (-B.bottom_z) + " L" + (-B.bottom_half_w) + " " + (-B.bottom_z) + " Z" }, world);
    var T = G.TUBE20;
    el("rect", { x: -T.d / 2, y: -T.z1, width: T.d, height: T.z1 - T.z0, "class": "cf" }, world);
    // butterfly mount: two lobes centred on the airframe-tube holes, outer width 2*half_w, central notch on top
    var M = G.MOUNT, LR = M.half_w - M.hole_y;
    function lobe(sd, deg) { var a = deg * Math.PI / 180; return [sd * M.hole_y + LR * Math.cos(a), M.hole_z + LR * Math.sin(a)]; }
    var a1 = lobe(1, -120), a2 = lobe(1, 110), b1 = lobe(-1, 70), b2 = lobe(-1, 300);
    el("path", { "class": "mount", d:
      "M-14 " + (-M.z0) + " L14 " + (-M.z0) + " L" + X(a1) + " " + Y(a1) +
      " A" + LR + " " + LR + " 0 1 0 " + X(a2) + " " + Y(a2) +
      " L16 " + (-(M.z1 - 1)) + " Q0 " + (-(M.z1 - 22)) + " -16 " + (-(M.z1 - 1)) +
      " L" + X(b1) + " " + Y(b1) + " A" + LR + " " + LR + " 0 1 0 " + X(b2) + " " + Y(b2) + " Z" }, world);
    el("circle", { cx: M.hole_y, cy: -M.hole_z, r: M.hole_d / 2, "class": "hole" }, world);
    el("circle", { cx: -M.hole_y, cy: -M.hole_z, r: M.hole_d / 2, "class": "hole" }, world);

    // pins and pivots on top
    var pinL = el("circle", { r: G.PIN_D / 2 + .4, "class": "pin" }, world);
    var pinR = el("circle", { r: G.PIN_D / 2 + .4, "class": "pin" }, world);
    [-1, 1].forEach(function (sd) {
      el("circle", { cx: sd * G.PIVOT_Y, cy: 0, r: 4.2, "class": "pivot" }, world);
    });

    // linkage geometry overlay
    var geom = el("g", { "class": "geom-layer" }, world);
    var chordR = el("line", { "class": "geom dash" }, geom), chordL = el("line", { "class": "geom dash" }, geom);
    var phiArc = el("path", { "class": "geom" }, geom);
    var phiTxt = el("text", { "class": "geom-text" }, geom); phiTxt.textContent = "φ";
    var ext0 = el("line", { "class": "ext" }, geom), ext1 = el("line", { "class": "ext" }, geom);
    var dimLine = el("line", { "class": "geom" }, geom);
    var dimA = el("path", { "class": "geom" }, geom), dimB = el("path", { "class": "geom" }, geom);
    var dimTxt = el("text", { "class": "geom-text" }, geom);

    // part labels
    var labels = el("g", { "aria-hidden": "true" }, world);
    var lSlot = el("text", { "class": "lbl", x: -160 }, labels); lSlot.textContent = "pin in slot";
    var lSlotLead = el("path", { "class": "lead" }, labels);
    var lPiv = el("text", { "class": "lbl", x: -160, y: 22 }, labels); lPiv.textContent = "arm pivot";
    el("path", { "class": "lead", d: "M-118 19 L-50 3" }, labels);
    var lBr = el("text", { "class": "lbl", x: 40, y: -132 }, labels); lBr.textContent = "bracket (fixed)";

    var stateEl = document.getElementById("g-state");
    var rS = document.getElementById("r-s"), rPhi = document.getElementById("r-phi"),
        rPin = document.getElementById("r-pin"), rOpen = document.getElementById("r-open");

    function render(s) {
      var phi = armAngle(s), py = pinY(s);
      world.setAttribute("transform", "translate(0 " + fmt(s, 3) + ")");
      slider.setAttribute("transform", "translate(0 " + fmt(-s, 3) + ")");
      var R = armGeometry(s, 1), L = armGeometry(s, -1);
      var dR = pathOf([R.pin, R.knee].concat(R.jaw)), dL = pathOf([L.pin, L.knee].concat(L.jaw));
      armRo.setAttribute("d", dR); armRf.setAttribute("d", dR);
      armLo.setAttribute("d", dL); armLf.setAttribute("d", dL);
      padR.setAttribute("cx", X(R.pad)); padR.setAttribute("cy", Y(R.pad));
      padL.setAttribute("cx", X(L.pad)); padL.setAttribute("cy", Y(L.pad));
      pinR.setAttribute("cx", X(R.pin)); pinR.setAttribute("cy", Y(R.pin));   // right arm's pin sits in the LEFT slot
      pinL.setAttribute("cx", X(L.pin)); pinL.setAttribute("cy", Y(L.pin));

      // geometry: chords pivot->pin, phi at the right pivot, s between pivot line and pin line
      chordR.setAttribute("x1", G.PIVOT_Y); chordR.setAttribute("y1", 0); chordR.setAttribute("x2", X(R.pin)); chordR.setAttribute("y2", Y(R.pin));
      chordL.setAttribute("x1", -G.PIVOT_Y); chordL.setAttribute("y1", 0); chordL.setAttribute("x2", X(L.pin)); chordL.setAttribute("y2", Y(L.pin));
      var ra = 34, ax = G.PIVOT_Y - ra * Math.cos(phi), ay = -ra * Math.sin(phi);
      phiArc.setAttribute("d", "M" + (G.PIVOT_Y - ra) + " 0 L" + (G.PIVOT_Y - ra - 8) + " 0 M" + (G.PIVOT_Y - ra) + " 0 A" + ra + " " + ra + " 0 0 1 " + fmt(ax, 2) + " " + fmt(ay, 2));
      phiArc.setAttribute("opacity", s > 1 ? 1 : 0);
      var ha = phi / 2, tr = ra + 9;
      phiTxt.setAttribute("x", fmt(G.PIVOT_Y - tr * Math.cos(ha) - 3, 2)); phiTxt.setAttribute("y", fmt(-tr * Math.sin(ha) + 4, 2));
      phiTxt.setAttribute("opacity", s > 6 ? 1 : 0);
      var dx = 136;
      ext0.setAttribute("x1", G.PIVOT_Y + 6); ext0.setAttribute("y1", 0); ext0.setAttribute("x2", dx + 5); ext0.setAttribute("y2", 0);
      ext1.setAttribute("x1", fmt(R.pin[0] < 0 ? py + 6 : py + 6, 2)); ext1.setAttribute("y1", fmt(-s, 2)); ext1.setAttribute("x2", dx + 5); ext1.setAttribute("y2", fmt(-s, 2));
      dimLine.setAttribute("x1", dx); dimLine.setAttribute("y1", 0); dimLine.setAttribute("x2", dx); dimLine.setAttribute("y2", fmt(-s, 2));
      var show = s > 7;
      dimA.setAttribute("d", show ? "M" + (dx - 3) + " -5 L" + dx + " 0 L" + (dx + 3) + " -5" : "");
      dimB.setAttribute("d", show ? "M" + (dx - 3) + " " + fmt(-s + 5, 2) + " L" + dx + " " + fmt(-s, 2) + " L" + (dx + 3) + " " + fmt(-s + 5, 2) : "");
      dimLine.setAttribute("opacity", s > .5 ? 1 : 0);
      dimTxt.textContent = "s";
      dimTxt.setAttribute("x", dx + 5); dimTxt.setAttribute("y", fmt(-s / 2 + 4, 2));
      dimTxt.setAttribute("opacity", s > 10 ? 1 : 0);

      // labels that follow moving parts (slider coords are relative to the pin line z = s)
      lSlot.setAttribute("y", fmt(-s - 16, 2));
      lSlotLead.setAttribute("d", "M-120 " + fmt(-s - 13, 2) + " L" + fmt(-py, 2) + " " + fmt(-s - 3, 2));

      // readouts
      var gap = 2 * (Math.abs(R.pad[0]) - G.PAD_R);
      rS.innerHTML = fmt(s, 1) + " <small>mm</small>";
      rPhi.innerHTML = fmt(phi * 180 / Math.PI, 1) + " <small>°</small>";
      rPin.innerHTML = fmt(py, 1) + " <small>mm</small>";
      rOpen.innerHTML = fmt(gap, 0) + " <small>mm · pipe Ø90</small>";
      var st = s <= 1 ? "released" : (s >= G.S_GRIP - 0.5 ? "gripped" : "closing");
      if (stateEl.getAttribute("data-state") !== st) {
        stateEl.setAttribute("data-state", st);
        stateEl.textContent = st === "released" ? "Released" : st === "gripped" ? "Gripped · locked" : "Closing";
      }
      input.setAttribute("aria-valuetext", fmt(s, 1) + " millimetres, arm angle " + fmt(phi * 180 / Math.PI, 1) + " degrees, " + st);
    }

    var cur = 0, anim = null, playing = false, touched = false;
    var playBtn = document.getElementById("g-play");
    function setS(s) { cur = s; input.value = s; render(s); }
    input.addEventListener("input", function () { touched = true; stop(); cur = parseFloat(input.value); render(cur); });

    function ease(t) { return 0.5 - 0.5 * Math.cos(Math.PI * t); }
    // one cycle: 0 -> 63 (1.6 s), hold, 63 -> 0 (1.2 s), hold
    function loop(t0, once) {
      var T1 = 1600, H1 = 900, T2 = 1200, H2 = 700, P = T1 + H1 + T2 + H2;
      function frame(now) {
        var t = now - t0;
        if (once && t >= T1) { setS(G.S_GRIP); stop(); return; }
        t = t % P;
        var s = t < T1 ? G.S_GRIP * ease(t / T1) : t < T1 + H1 ? G.S_GRIP :
          t < T1 + H1 + T2 ? G.S_GRIP * (1 - ease((t - T1 - H1) / T2)) : 0;
        setS(Math.round(s * 10) / 10);
        anim = requestAnimationFrame(frame);
      }
      anim = requestAnimationFrame(frame);
    }
    function start(once) {
      stop(); playing = !once;
      if (playing) setPlayUI(true);
      var startS = cur, t0 = performance.now();
      // begin from the current stroke on the closing branch
      if (startS > 0 && !once) t0 -= 1600 * (Math.acos(1 - 2 * startS / G.S_GRIP) / Math.PI);
      if (once) setS(0);
      loop(t0, once);
    }
    function stop() { if (anim) cancelAnimationFrame(anim); anim = null; if (playing) { playing = false; setPlayUI(false); } }
    function setPlayUI(on) {
      playBtn.setAttribute("aria-pressed", on ? "true" : "false");
      playBtn.querySelector("use").setAttribute("href", on ? "#i-pause" : "#i-play");
      playBtn.querySelector("span").textContent = on ? "Pause" : "Animate";
    }
    playBtn.addEventListener("click", function () { touched = true; if (playing) stop(); else start(false); });

    var geomBtn = document.getElementById("g-geom");
    geomBtn.addEventListener("click", function () {
      var on = geomBtn.getAttribute("aria-pressed") !== "true";
      geomBtn.setAttribute("aria-pressed", on ? "true" : "false");
      geom.classList.toggle("off", !on);
    });

    setS(0);
    // deep link: index.html?s=40#gripper opens the widget at that stroke
    var q = parseFloat(new URLSearchParams(location.search).get("s"));
    if (!isNaN(q)) { touched = true; setS(Math.max(0, Math.min(G.S_GRIP, q))); }
    // close the clamp once when the widget first scrolls into view
    if (!reduceMotion && "IntersectionObserver" in window) {
      var io = new IntersectionObserver(function (entries) {
        if (entries[0].isIntersecting) { io.disconnect(); if (!touched) start(true); }
      }, { threshold: 0.45 });
      io.observe(svg);
    }
  }

  /* =====================================================================
     2. Flip-test calibration chart + table (data from <script id="flip-data">)
     ===================================================================== */
  function initChart() {
    var svg = document.getElementById("flip-chart"), src = document.getElementById("flip-data");
    if (!svg || !src) return;
    var data;
    try { data = JSON.parse(src.textContent); } catch (e) { console.error("flip-data JSON", e); return; }
    var rows = data.rows, unit = data.unit || "N·mm";
    var tip = document.getElementById("flip-tip"), wrap = svg.parentNode;
    var title = svg.querySelector("title"), lastW = 0;
    // the chart is drawn in CSS pixels of its container, so text stays legible on phones
    function draw() {
      var W = Math.round(Math.max(300, Math.min(560, wrap.clientWidth || 560)));
      if (W === lastW) return;
      lastW = W;
      while (svg.lastChild && svg.lastChild !== title) svg.removeChild(svg.lastChild);
      svg.setAttribute("viewBox", "0 0 " + W + " 300");
      var H = 300, m = { l: 52, r: 10, t: 26, b: 34 };
      var iw = W - m.l - m.r, ih = H - m.t - m.b;
      var vmax = Math.max.apply(null, rows.map(function (r) { return Math.max(r.hardware, r.sim); }));
      var step = vmax > 1200 ? 400 : vmax > 600 ? 200 : 100, top = Math.ceil(vmax * 1.1 / step) * step;
      function yv(v) { return m.t + ih * (1 - v / top); }

      for (var v = 0; v <= top; v += step) {
        el("line", { x1: m.l, x2: W - m.r, y1: yv(v), y2: yv(v), "class": v === 0 ? "baseline" : "gridline" }, svg);
        var t = el("text", { x: m.l - 8, y: yv(v) + 4, "text-anchor": "end", "class": "tick" }, svg); t.textContent = v.toLocaleString("en-US");
      }
      var yt = el("text", { x: m.l - 8, y: 12, "text-anchor": "end", "class": "tick" }, svg); yt.textContent = unit;

      var band = iw / rows.length, bw = 24, gap = 2;
      function showTip(evt, html, bx, by) {
        tip.innerHTML = html; tip.style.opacity = 1;
        var rect = svg.getBoundingClientRect(), wr = wrap.getBoundingClientRect(), sc = rect.width / W;
        var x = rect.left - wr.left + bx * sc, y = rect.top - wr.top + by * sc;
        tip.style.left = Math.max(0, Math.min(x - tip.offsetWidth / 2, wr.width - tip.offsetWidth)) + "px";
        tip.style.top = (y - tip.offsetHeight - 10) + "px";
      }
      function hideTip() { tip.style.opacity = 0; }
      function barPath(x, y0, y1, w) {
        var rr = Math.min(4, (y0 - y1)); // rounded data end, square at the baseline
        return "M" + x + " " + y0 + " L" + x + " " + (y1 + rr) + " Q" + x + " " + y1 + " " + (x + rr) + " " + y1 +
          " L" + (x + w - rr) + " " + y1 + " Q" + (x + w) + " " + y1 + " " + (x + w) + " " + (y1 + rr) + " L" + (x + w) + " " + y0 + " Z";
      }
      rows.forEach(function (r, i) {
        var cx = m.l + band * (i + 0.5), x1 = cx - bw - gap / 2, x2 = cx + gap / 2;
        [["hardware", "Hardware", "s1", x1], ["sim", "Isaac Sim", "s2", x2]].forEach(function (s) {
          var val = r[s[0]], g = el("g", { "class": "bar-g", tabindex: 0, role: "img",
            "aria-label": s[1] + ", " + r.load_kg.toFixed(1) + " kg: " + val + " " + unit }, svg);
          el("rect", { x: s[3] - 6, y: m.t, width: bw + 12, height: ih, "class": "hit" }, g);
          el("path", { d: barPath(s[3], yv(0), yv(val), bw), "class": s[2] }, g);
          var d = r.sim - r.hardware;
          var html = '<span class="k">' + s[1] + " · W = " + r.load_kg.toFixed(1) + " kg</span><br><b>" + Math.round(val).toLocaleString("en-US") + " " + unit + "</b>" +
            (s[0] === "sim" ? '<br><span class="k">vs hardware: ' + (d >= 0 ? "+" : "−") + Math.abs(Math.round(d)) + " (" + (d >= 0 ? "+" : "−") + fmt(Math.abs(100 * d / r.hardware), 1) + " %)</span>" : "");
          function on(e) { showTip(e, html, s[3] + bw / 2, yv(val) - 16); }
          g.addEventListener("mouseenter", on); g.addEventListener("focus", on);
          g.addEventListener("mouseleave", hideTip); g.addEventListener("blur", hideTip);
        });
        // one selective label per group: simulation error relative to hardware (exact values in tooltip + table)
        var dd = r.sim - r.hardware, dl = el("text", { x: cx, y: yv(Math.max(r.hardware, r.sim)) - 8, "text-anchor": "middle", "class": "delta" }, svg);
        dl.textContent = "sim " + (dd >= 0 ? "+" : "−") + fmt(Math.abs(100 * dd / r.hardware), 1) + " %";
        var xl = el("text", { x: cx, y: H - 10, "text-anchor": "middle", "class": "xlab" }, svg);
        xl.textContent = "W = " + r.load_kg.toFixed(1) + " kg";
      });
    }
    draw();
    var rt;
    window.addEventListener("resize", function () { clearTimeout(rt); rt = setTimeout(draw, 150); });

    // table + stats
    var tb = document.querySelector("#flip-table tbody"), se = 0, ape = 0;
    rows.forEach(function (r) {
      var d = r.sim - r.hardware; se += d * d; ape += Math.abs(d) / r.hardware;
      var tr = document.createElement("tr");
      tr.innerHTML = "<td>" + r.load_kg.toFixed(1) + " kg</td><td>" + Math.round(r.hardware).toLocaleString("en-US") + "</td><td>" +
        Math.round(r.sim).toLocaleString("en-US") + "</td><td>" + (d >= 0 ? "+" : "−") + Math.abs(Math.round(d)) + " <span class='muted'>(" +
        (d >= 0 ? "+" : "−") + fmt(Math.abs(100 * d / r.hardware), 1) + "%)</span></td>";
      tb.appendChild(tr);
    });
    var rmse = Math.sqrt(se / rows.length), mape = 100 * ape / rows.length;
    if (data.fit) document.getElementById("flip-caption").textContent = "Critical flip torque, " + unit + ". Fitted contact parameters: " + data.fit + ".";
    document.getElementById("flip-stats").innerHTML =
      '<div><span class="v">' + Math.round(rmse) + ' <small style="font-size:.6em;font-weight:600">' + unit + '</small></span><span class="l">RMSE over ' + rows.length + " loads</span></div>" +
      '<div><span class="v">' + fmt(mape, 1) + ' %</span><span class="l">mean absolute error</span></div>';
  }

  /* =====================================================================
     3. Small page helpers
     ===================================================================== */
  function initCopy() {
    document.querySelectorAll("button.copy").forEach(function (b) {
      b.addEventListener("click", function () {
        var pre = document.getElementById(b.getAttribute("data-copy")), text = pre.innerText.replace(/\s+$/, "") + "\n";
        var label = b.querySelector("span");
        function done(ok) { label.textContent = ok ? "Copied" : "Press Ctrl+C"; setTimeout(function () { label.textContent = "Copy"; }, 1600); }
        if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(text).then(function () { done(true); }, function () { done(false); });
        else {
          var r = document.createRange(); r.selectNodeContents(pre);
          var sel = window.getSelection(); sel.removeAllRanges(); sel.addRange(r);
          var ok = false; try { ok = document.execCommand("copy"); } catch (e) {}
          done(ok);
        }
      });
    });
  }

  function initLightbox() {
    var dlg = document.getElementById("lightbox");
    if (!dlg || typeof dlg.showModal !== "function") return;
    var img = document.getElementById("lightbox-img"), cap = document.getElementById("lightbox-cap");
    document.addEventListener("click", function (e) {
      var t = e.target;
      if (t.tagName === "IMG" && t.classList.contains("zoomable") && !t.closest(".missing")) {
        img.src = t.currentSrc || t.src; img.alt = t.alt;
        var fc = t.closest("figure") && t.closest("figure").querySelector("figcaption");
        cap.textContent = fc ? fc.textContent : t.alt;
        dlg.showModal();
      }
    });
    dlg.addEventListener("click", function (e) { if (e.target === dlg || e.target.id === "lightbox-close") dlg.close(); });
  }

  function initNav() {
    var links = document.querySelectorAll(".topnav li a");
    if (!("IntersectionObserver" in window) || !links.length) return;
    var map = {};
    links.forEach(function (a) { map[a.getAttribute("href").slice(1)] = a; });
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (en.isIntersecting && map[en.target.id]) {
          links.forEach(function (a) { a.classList.remove("active"); });
          map[en.target.id].classList.add("active");
        }
      });
    }, { rootMargin: "-45% 0px -50% 0px" });
    document.querySelectorAll("main section[id]").forEach(function (s) { io.observe(s); });
  }

  function initTeaser() {
    var v = document.querySelector("#teaser video");
    if (!v) return;
    if (reduceMotion) { v.removeAttribute("autoplay"); v.pause(); }
  }

  function boot() { initGripper(); initChart(); initCopy(); initLightbox(); initNav(); initTeaser(); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot); else boot();
})();
