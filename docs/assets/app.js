(function () {
  const $ = (id) => document.getElementById(id);
  const fx = (v, d = 2) => Number(v).toFixed(d);

  /* ---------- progress bar and nav highlight ---------- */
  const bar = $("bar");
  const links = [...document.querySelectorAll("nav a[href^='#']")];
  const parts = links.map((a) => document.querySelector(a.getAttribute("href")));
  function onScroll() {
    const h = document.documentElement;
    bar.style.width = (100 * h.scrollTop / (h.scrollHeight - h.clientHeight || 1)) + "%";
    let cur = -1;
    parts.forEach((p, i) => { if (p && p.getBoundingClientRect().top < 120) cur = i; });
    links.forEach((a, i) => a.classList.toggle("on", i === cur));
  }
  addEventListener("scroll", onScroll, { passive: true }); onScroll();

  /* ---------- slide 5: KV growth ---------- */
  const CTX = [2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288];
  const name = (t) => (t >= 1024 ? Math.round(t / 1024) + "k" : t) + " tokens";
  function kv() {
    const t = CTX[+$("kvctx").value];
    const gb = t * 131072 / 1e9;                       // 128 KiB of BF16 KV per token (LLaMA-3.1-8B)
    const fit = Math.floor((0.9 * 80 - 1 - 15) / gb);  // 90% of 80 GB, minus 1 GB workspace and 15 GB weights
    const B = Math.min(8, Math.max(1, fit));
    const share = B * gb / (15 + B * gb);
    $("kvctxv").textContent = name(t);
    $("kvgb").textContent = fx(gb, gb < 10 ? 2 : 1) + " GB";
    $("kvbar").style.width = Math.min(100, 100 * gb / 70) + "%";
    $("kvfit").textContent = fit >= 1 ? fit : "none";
    $("kvshare").textContent = Math.round(100 * share) + "%";
    $("kvtxt").textContent = fit < 1 ? "capacity: needs 2+ GPUs" : fit < 8 ? "KV traffic and batch capacity" : share < 0.5 ? "weight reads" : "KV traffic";
    $("kvtxt").style.fontSize = "17px";
  }
  $("kvctx").addEventListener("input", kv); kv();

  /* ---------- slide 12: laws ---------- */
  const num = (id) => parseFloat($(id).value);
  function laws() {
    const C = num("l1c"), W = num("l1w");
    $("l1o").textContent = C >= W ? "unbounded" : fx(1 / (1 - C / W)) + "×";
    const k = num("l2k"), r = num("l2r"), b = num("l2b");
    $("l2o").textContent = fx(b / ((1 - k) + k * b / r)) + "×";
    const n = num("l3n"), kk = num("l3k"), rr = num("l3r"), s = num("l3s");
    const kc = kk / ((n + kk) * (1 - 1 / rr));
    $("l3kc").textContent = fx(kc);
    $("l3o").textContent = kc >= 1 ? "never (κc ≥ 1)" : fx(s * kc / (1 - kc), 1) + "k";
  }
  document.querySelectorAll("#s12 input").forEach((e) => e.addEventListener("input", laws)); laws();

  /* ---------- explorer ---------- */
  let DATA = null;
  const EV = ["", "StreamingLLM-", "Quest-"];
  function label(r) {
    const [sram, st, bits, g, ev, bud] = r;
    const p = [];
    if (sram) p.push("+" + sram + " MB SRAM");
    if (st) p.push("+" + st + " HBM stack" + (st > 1 ? "s" : ""));
    p.push(bits === 16 ? "BF16 KV" : "INT" + bits + (g ? " g" + g : "") + " KV");
    if (ev) p.push(EV[ev] + (bud >= 1024 ? bud / 1024 + "k" : bud));
    return p.join(" · ");
  }
  const fam = (r) => {
    const comp = r[2] < 16 || r[4] > 0;
    if (r[0] > 0) return null;                 // SRAM combinations are covered by "best overall"
    if (!comp && r[1] === 0) return "base";
    if (!comp) return "hbm";
    return r[1] === 0 ? "comp" : "both";
  };
  function ex() {
    if (!DATA) return;
    const m = $("exm").value, c = $("exc").value, gate = +$("exg").value, budget = +$("exa").value;
    const measured = $("exq").checked, wide = $("exi").checked, noev = $("exe").checked;
    $("exav").textContent = budget >= 400 ? "no limit" : budget + " mm²";
    const base = DATA.base[m][c];
    const ok = DATA.rows[m][c].filter((r) =>
      r[11] <= gate && r[8] <= budget && (!measured || r[12] === 1 || r[11] === 0) && (!wide || r[2] >= 8) && (!noev || r[4] === 0));
    const best = (rows) => rows.reduce((a, r) => (!a || r[7] > a[7] + 1e-9 || (Math.abs(r[7] - a[7]) < 1e-9 && r[8] < a[8]) ? r : a), null);
    const all = best(ok);
    const gpus = base.n_chips > 1 ? base.n_chips + " GPUs" : "1 GPU";
    const sw = (a) => `<div class="v">${a}</div>`;
    let h = "";
    if (all) {
      const chips = [];
      chips.push(all[11] === 0 ? '<span class="chip g">no quality cost</span>' : `<span class="chip ${all[12] ? "g" : "o"}">perplexity +${fx(all[11], 2)}%${all[12] ? " (measured row)" : " (not a measured row)"}</span>`);
      if (all[2] <= 4) chips.push('<span class="chip o">INT4 or below: borderline on quality (our measurements: g64 +0.7 to +1.8%, g128 +1.1 to +2.5%)</span>');
      if (all[4] > 0 && c !== "8k") chips.push('<span class="chip o">eviction quality at this context is not measured</span>');
      h = `<p style="margin:14px 0 4px"><b>Best design (${gpus}):</b> ${label(all)}</p><div class="chips">${chips.join("")}</div>
      <div class="res">
        <div>${sw(fx(all[7]) + "×")}<div class="l">speedup over BF16 (${fx(base.tok_s, 0)} tokens/s at batch ${base.B})</div></div>
        <div>${sw(fx(all[9], 0))}<div class="l">tokens/s at batch ${all[6]}</div></div>
        <div>${sw(all[8] + " mm²")}<div class="l">added silicon</div></div>
        <div>${sw((all[10] <= base.mj ? "−" : "+") + Math.round(Math.abs(100 * (1 - all[10] / base.mj))) + "%")}<div class="l">energy per token, model-only (${fx(all[10], 0)} vs ${fx(base.mj, 0)} mJ)</div></div>
      </div>`;
    } else h = "<p>No design satisfies these limits.</p>";
    $("exres").innerHTML = h;

    const defs = [["hbm", "More HBM only", "w"], ["comp", "Compression only", "g"], ["both", "Compression + HBM", "o"], ["sram", "More SRAM only", "w"]];
    const fb = {};
    ok.forEach((r) => {
      const f = r[0] > 0 && r[1] === 0 && r[2] === 16 && r[4] === 0 ? "sram" : fam(r);
      if (f && f !== "base") (fb[f] = fb[f] || []).push(r);
    });
    const top = Math.max(1.05, all ? all[7] : 1, ...defs.map(([k]) => (fb[k] ? best(fb[k])[7] : 0)));
    $("exbars").innerHTML = defs.map(([k, nm, col]) => {
      const b = fb[k] ? best(fb[k]) : null;
      return `<div class="barrow"><span>${nm}</span><div class="track"><div class="fill ${col}" style="width:${b ? 100 * b[7] / top : 0}%"></div></div><span class="val">${b ? fx(b[7]) + "× · " + b[8] + " mm²" : "none in limits"}</span></div>`;
    }).join("");
  }
  ["exm", "exc", "exg", "exa", "exq", "exi", "exe"].forEach((id) => $(id).addEventListener("input", ex));
  let loading = false;
  function load() {
    if (loading) return; loading = true;
    fetch("data/sweep.json").then((r) => r.json()).then((d) => { DATA = d; ex(); allModels(); })
      .catch(() => { loading = false; $("exres").innerHTML = '<p class="note">The explorer loads <code>data/sweep.json</code>; open this page through a web server (for example <code>python3 -m http.server</code> in the docs folder) or from GitHub Pages.</p>'; });
  }
  $("exres").innerHTML = '<p class="note">Loading the sweep data…</p>';
  const lazyEls = [$("explore"), $("alltab")].filter(Boolean);
  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) { io.disconnect(); load(); } }, { rootMargin: "600px" });
    lazyEls.forEach((e) => io.observe(e));
  } else load();
  document.querySelectorAll("details.d").forEach((d) => d.addEventListener("toggle", () => { if (d.open) load(); }));

  /* ---------- phone helpers: jump menu, zoomable figures, scrollable tables, expand all ---------- */
  const jump = $("jump");
  document.querySelectorAll(".part[id], #more, #explore, #qa, #glossary").forEach((p) => {
    const h = p.querySelector("h2"), k = p.querySelector(".kick");
    if (!h) return;
    const o = document.createElement("option");
    o.value = p.id; o.textContent = "▸ " + (k ? k.textContent : h.textContent).slice(0, 40);
    jump.appendChild(o);
  });
  document.querySelectorAll("section.s").forEach((sec) => {
    const b = sec.querySelector(".badge"), h = sec.querySelector("h3");
    if (!b || !h) return;
    const o = document.createElement("option");
    o.value = sec.id; o.textContent = b.textContent.replace("SLIDE ", "") + " · " + h.textContent.slice(0, 44);
    jump.appendChild(o);
  });
  jump.addEventListener("change", () => { if (jump.value) { location.hash = "#" + jump.value; jump.value = ""; } });
  document.querySelectorAll("table").forEach((t) => {
    if (t.parentElement.classList.contains("scroll")) return;
    const w = document.createElement("div"); w.className = "scroll"; t.parentNode.insertBefore(w, t); w.appendChild(t);
  });
  const lb = document.createElement("div"); lb.id = "lb"; lb.innerHTML = "<span>×</span><img alt=''>"; document.body.appendChild(lb);
  document.addEventListener("click", (e) => {
    if (e.target.matches("figure img")) { lb.querySelector("img").src = e.target.dataset.full || e.target.src; lb.classList.add("on"); }
    else if (lb.classList.contains("on")) lb.classList.remove("on");
  });
  addEventListener("keydown", (e) => { if (e.key === "Escape") lb.classList.remove("on"); });
  let opened = false;
  $("expand").addEventListener("click", (e) => {
    e.preventDefault(); opened = !opened;
    document.querySelectorAll("details.d").forEach((d) => (d.open = opened));
    e.target.textContent = opened ? "Collapse all" : "Expand all";
  });
  if (location.hash) { const t = document.querySelector(location.hash); const d = t && t.closest("details"); if (d) d.open = true; }

  /* ---------- swipeable figure groups ---------- */
  document.querySelectorAll(".car").forEach((c) => {
    const tr = c.querySelector(".track"), figs = [...tr.children], dots = c.querySelector(".dots"), cnt = c.querySelector(".cnt");
    const pv = c.querySelector(".pv"), nx = c.querySelector(".nx");
    figs.forEach((_, i) => { const d = document.createElement("i"); dots.appendChild(d); });
    const cur = () => Math.round(tr.scrollLeft / (tr.clientWidth + 12));
    const upd = () => {
      const i = Math.max(0, Math.min(figs.length - 1, cur()));
      [...dots.children].forEach((d, j) => d.classList.toggle("on", j === i));
      cnt.textContent = (i + 1) + "/" + figs.length; pv.disabled = i === 0; nx.disabled = i === figs.length - 1;
    };
    const go = (i) => tr.scrollTo({ left: Math.max(0, Math.min(figs.length - 1, i)) * (tr.clientWidth + 12), behavior: "smooth" });
    pv.addEventListener("click", () => go(cur() - 1)); nx.addEventListener("click", () => go(cur() + 1));
    tr.addEventListener("scroll", () => requestAnimationFrame(upd), { passive: true });
    tr.addEventListener("keydown", (e) => { if (e.key === "ArrowRight") go(cur() + 1); if (e.key === "ArrowLeft") go(cur() - 1); });
    dots.addEventListener("click", (e) => { const i = [...dots.children].indexOf(e.target); if (i >= 0) go(i); });
    upd();
  });

  /* ---------- all-models table ---------- */
  function allModels() {
    if (!DATA) return;
    const names = { "llama3.1-8b": "LLaMA-3.1-8B", "qwen2.5-7b": "Qwen-2.5-7B", "deepseek-v2-lite": "DeepSeek-V2-Lite", "llama3-70b": "LLaMA-3-70B (8 GPUs)" };
    const best = (rows) => rows.reduce((a, r) => (!a || r[7] > a[7] ? r : a), null);
    const short = (r) => { const p = []; if (r[1]) p.push("+" + r[1] + " stacks"); p.push(r[2] === 16 ? "BF16" : "INT" + r[2] + (r[3] ? " g" + r[3] : "")); if (r[4]) p.push(EV[r[4]] + (r[5] >= 1024 ? r[5] / 1024 + "k" : r[5])); return p.join(", "); };
    let h = '<div class="scroll"><table><tr><th>Model</th><th>Context</th><th class="n">BF16 tok/s (batch)</th><th class="n">Best at 0 mm²</th><th class="n">Best within 138 mm²</th><th class="n">SRAM only</th></tr>';
    for (const m in names) for (const c of ["8k", "128k", "512k"]) {
      const b = DATA.base[m][c];
      const ok = DATA.rows[m][c].filter((r) => r[11] <= 1 && (r[12] === 1 || r[11] === 0));
      const z = best(ok.filter((r) => r[8] === 0)), a = best(ok.filter((r) => r[8] <= 138)), s = best(ok.filter((r) => r[0] > 0 && r[1] === 0 && r[2] === 16 && r[4] === 0));
      const cell = (r) => r ? `<b>${fx(r[7])}×</b><br><span style="color:var(--mute);font-size:12.5px">${short(r)}</span>` : "–";
      h += `<tr><td>${c === "8k" ? names[m] : ""}</td><td>${c}</td><td class="n">${fx(b.tok_s, 0)} (${b.B})</td><td class="n">${cell(z)}</td><td class="n">${cell(a)}</td><td class="n">${s ? fx(s[7]) + "×" : "–"}</td></tr>`;
    }
    $("alltab").innerHTML = h + "</table></div>";
  }
})();
