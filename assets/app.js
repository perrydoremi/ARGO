(() => {
  "use strict";
  const DATA = window.ARGO_DATA;
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const SVG = "http://www.w3.org/2000/svg";
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function h(tag, props = {}, ...children) {
    const node = tag === "svg" || props.__svg ? document.createElementNS(SVG, tag) : document.createElement(tag);
    for (const [k, v] of Object.entries(props)) {
      if (k === "__svg" || v === undefined || v === null || v === false) continue;
      if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
      else if (k === "html") node.innerHTML = v;
      else if (k === "text") node.textContent = v;
      else node.setAttribute(k, v === true ? "" : v);
    }
    for (const c of children.flat()) if (c !== null && c !== undefined && c !== false) node.append(c.nodeType ? c : document.createTextNode(c));
    return node;
  }
  const s = (tag, props = {}, ...children) => h(tag, { ...props, __svg: true }, ...children);
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const fmtInt = (n) => Number(n).toLocaleString("en-US");

  if (!DATA) {
    const grid = $("#comparison-grid");
    if (grid) grid.innerHTML = '<p class="loading">The data of the page is missing.</p>';
    return;
  }
  const STAGE = Object.fromEntries(DATA.stages.map((st) => [st.id, st]));

  const lightbox = (() => {
    const dialog = $("#lightbox");
    const image = $("#lightbox-image");
    const caption = $("#lightbox-caption");
    const prev = $("#lightbox-prev");
    const next = $("#lightbox-next");
    let items = [];
    let index = 0;
    function show(i) {
      index = (i + items.length) % items.length;
      image.src = items[index].src;
      image.alt = items[index].caption || "";
      caption.textContent = items[index].caption || "";
      prev.hidden = next.hidden = items.length < 2;
    }
    prev.addEventListener("click", () => show(index - 1));
    next.addEventListener("click", () => show(index + 1));
    $("#lightbox-close").addEventListener("click", () => dialog.close());
    dialog.addEventListener("click", (e) => {
      if (e.target === dialog) dialog.close();
    });
    dialog.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") show(index - 1);
      if (e.key === "ArrowRight") show(index + 1);
    });
    return {
      open(list, i = 0) {
        items = list;
        show(i);
        if (!dialog.open) dialog.showModal();
      },
    };
  })();
  for (const b of $$(".zoomable"))
    b.addEventListener("click", () => {
      const group = b.dataset.group ? $$(`.zoomable[data-group="${b.dataset.group}"]`) : [b];
      lightbox.open(group.map((g) => ({ src: g.dataset.zoom, caption: g.dataset.caption })), group.indexOf(b));
    });

  const bibtexCopy = $("#bibtex-copy");
  if (bibtexCopy)
    bibtexCopy.addEventListener("click", async () => {
      const code = $("#bibtex-code");
      let copied = false;
      try {
        await navigator.clipboard.writeText(code.textContent);
        copied = true;
      } catch {
        const range = document.createRange();
        range.selectNodeContents(code);
        const selection = getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        try {
          copied = document.execCommand("copy");
        } catch {
          copied = false;
        }
      }
      bibtexCopy.textContent = copied ? "Copied" : "Press Ctrl+C";
      setTimeout(() => (bibtexCopy.textContent = "Copy"), 1800);
    });

  function loadLazy(video) {
    if (video.dataset.src && !video.getAttribute("src")) {
      video.src = video.dataset.src;
      video.load();
    }
  }
  function createSync({ master, followers = () => [], ui = {}, scale = 1, format, onTime }) {
    let raf = 0;
    let wanted = false;
    const fmt = format || ((t, d) => `${t.toFixed(1)} / ${d.toFixed(1)} s`);
    const duration = () => (Number.isFinite(master.duration) && master.duration > 0 ? master.duration : Number(ui.range?.max || 0) / scale);
    function follow() {
      const t = master.currentTime;
      for (const v of followers()) {
        if (!v.getAttribute("src") && !v.querySelector("source")) continue;
        const until = v.dataset.until ? Number(v.dataset.until) : Infinity;
        const target = Math.min(t, until);
        const held = t >= until;
        if (v.readyState < 1) continue;
        const d = target - v.currentTime;
        if (Math.abs(d) > 0.25 || held || master.paused) {
          if (Math.abs(d) > 0.02) v.currentTime = target;
          v.playbackRate = 1;
        } else v.playbackRate = Math.abs(d) > 0.035 ? (d > 0 ? 1.12 : 0.88) : 1;
        if (!master.paused && !held && v.paused) v.play().catch(() => {});
        if ((master.paused || held) && !v.paused) v.pause();
      }
    }
    function paint() {
      const t = master.currentTime;
      if (ui.range && document.activeElement !== ui.range) ui.range.value = String(t * scale);
      if (ui.clock) ui.clock.textContent = fmt(t * scale, duration() * scale);
      if (onTime) onTime(t);
    }
    function tick() {
      follow();
      paint();
      raf = master.paused ? 0 : requestAnimationFrame(tick);
    }
    function reflect() {
      const on = !master.paused;
      if (ui.host) ui.host.classList.toggle("is-playing", on);
      if (ui.state) ui.state.textContent = on ? "Playing" : "Paused";
      if (ui.play) {
        ui.play.setAttribute("aria-label", on ? "Pause" : "Play");
        const glyph = ui.play.querySelector("span[aria-hidden]");
        if (glyph) glyph.textContent = on ? "❚❚" : "▶";
        else ui.play.textContent = on ? "❚❚ Pause" : "▶ Play";
      }
      if (on && !raf) raf = requestAnimationFrame(tick);
      if (!on) {
        follow();
        paint();
      }
    }
    function play() {
      wanted = true;
      [master, ...followers()].forEach(loadLazy);
      return master.play().catch(() => {});
    }
    function pause() {
      wanted = false;
      master.pause();
    }
    function seek(t) {
      master.currentTime = clamp(t, 0, Math.max(0, duration() - 0.001));
      follow();
      paint();
    }
    master.addEventListener("play", reflect);
    master.addEventListener("pause", reflect);
    master.addEventListener("seeked", () => {
      follow();
      paint();
    });
    master.addEventListener("loadedmetadata", () => {
      if (ui.range) ui.range.max = String(master.duration * scale);
      paint();
    });
    if (ui.play) ui.play.addEventListener("click", () => (master.paused ? play() : pause()));
    if (ui.restart)
      ui.restart.addEventListener("click", () => {
        seek(0);
        play();
      });
    if (ui.range) {
      ui.range.addEventListener("input", () => seek(Number(ui.range.value) / scale));
      ui.range.addEventListener("change", () => ui.range.blur());
    }
    reflect();
    return { play, pause, seek, follow, isWanted: () => wanted, destroy: () => cancelAnimationFrame(raf), master };
  }

  function playWhenVisible(target, sync, threshold = 0.3) {
    if (!("IntersectionObserver" in window)) return;
    let user = false;
    let seen = false;
    sync.master.addEventListener("pause", () => {
      if (seen) user = !document.hidden && sync.master.dataset.auto !== "1";
    });
    sync.master.addEventListener("play", () => (user = false));
    const io = new IntersectionObserver(
      (entries) => {
        for (const e of entries) {
          seen = e.isIntersecting;
          if (e.isIntersecting && !user) sync.play();
          else if (!e.isIntersecting) {
            sync.master.dataset.auto = "1";
            sync.pause();
            requestAnimationFrame(() => delete sync.master.dataset.auto);
          }
        }
      },
      { threshold },
    );
    io.observe(target);
    return io;
  }

  function createDivider(box, range, button, start = 46) {
    let auto = !reducedMotion;
    let raf = 0;
    const t0 = performance.now();
    const set = (v) => {
      box.style.setProperty("--split", `${v}%`);
      range.value = String(v);
      range.setAttribute("aria-valuetext", `${Math.round(v)} percent dormant`);
    };
    const label = () => {
      if (!button) return;
      button.textContent = auto ? "Pause divider" : "Animate divider";
      button.setAttribute("aria-pressed", String(auto));
    };
    let visible = true;
    function frame(now) {
      if (auto && visible && box.isConnected) {
        set(50 + 24 * Math.sin(((now - t0) / 1000) * ((2 * Math.PI) / 9) - 0.2));
        raf = requestAnimationFrame(frame);
      } else raf = 0;
    }
    if ("IntersectionObserver" in window)
      new IntersectionObserver((entries) => {
        visible = entries[entries.length - 1].isIntersecting;
        if (visible && auto && !raf) raf = requestAnimationFrame(frame);
      }).observe(box);
    range.addEventListener("input", () => {
      auto = false;
      label();
      set(Number(range.value));
    });
    if (button)
      button.addEventListener("click", () => {
        auto = !auto;
        label();
        if (auto && !raf) raf = requestAnimationFrame(frame);
      });
    set(start);
    label();
    if (auto) raf = requestAnimationFrame(frame);
    return { stop: () => cancelAnimationFrame(raf) };
  }

  function createStagePicker({ host, base, labelEl, dir, initial = "harvest", onChange }) {
    const ids = ["budbreak", "bloom", "harvest"];
    function choose(id) {
      for (const b of $$("button", host)) {
        const on = b.dataset.stage === id;
        b.classList.toggle("active", on);
        b.setAttribute("aria-pressed", String(on));
      }
      if (labelEl) labelEl.textContent = STAGE[id].label;
      const wasPlaying = !base.paused;
      base.poster = `${dir}/${id}.jpg`;
      base.src = `${dir}/${id}.mp4`;
      base.load();
      if (onChange) onChange(id, wasPlaying);
    }
    for (const id of ids) host.append(h("button", { type: "button", "data-stage": id, text: STAGE[id].label, onclick: () => choose(id) }));
    choose(initial);
    return { choose };
  }

  (() => {
    const dormant = $("#teaser-dormant-video");
    const stage = $("#teaser-stage-video");
    const input = $("#teaser-input-video");
    if (!dormant) return;
    const sync = createSync({
      master: dormant,
      followers: () => [stage, input],
      ui: { play: $("#teaser-play"), restart: $("#teaser-restart"), range: $("#teaser-time"), clock: $("#teaser-clock"), state: $("#teaser-state"), host: $("#teaser-scene") },
    });
    createStagePicker({ host: $("#teaser-stages"), base: stage, labelEl: $("#teaser-stage-label"), dir: "assets/teaser", onChange: () => stage.addEventListener("loadeddata", () => sync.follow(), { once: true }) });
    createDivider($("#teaser-compare"), $("#teaser-range"), $("#teaser-motion"));
    playWhenVisible($("#teaser-compare"), sync, 0.35);

    const grid = $("#teaser-reconstruction");
    const handle = $("#teaser-divider");
    const DEFAULT = 24;
    const setColumns = (pct) => {
      const v = clamp(pct, 16, 36);
      grid.style.setProperty("--input-column", `${v}fr`);
      grid.style.setProperty("--scene-column", `${100 - v}fr`);
      handle.setAttribute("aria-valuenow", String(Math.round(v)));
      handle.setAttribute("aria-valuetext", `Input video ${Math.round(v)} percent, scene ${Math.round(100 - v)} percent`);
    };
    let dragging = false;
    handle.addEventListener("pointerdown", (e) => {
      dragging = true;
      handle.setPointerCapture(e.pointerId);
      grid.classList.add("is-resizing");
    });
    handle.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const r = grid.getBoundingClientRect();
      setColumns(((e.clientX - r.left) / r.width) * 100);
    });
    const end = () => {
      dragging = false;
      grid.classList.remove("is-resizing");
    };
    handle.addEventListener("pointerup", end);
    handle.addEventListener("pointercancel", end);
    handle.addEventListener("dblclick", () => setColumns(DEFAULT));
    handle.addEventListener("keydown", (e) => {
      const now = Number(handle.getAttribute("aria-valuenow"));
      if (e.key === "ArrowLeft") setColumns(now - 2);
      if (e.key === "ArrowRight") setColumns(now + 2);
      if (e.key === "Home") setColumns(DEFAULT);
    });
    setColumns(DEFAULT);
  })();

  (() => {
    const G = DATA.gallery;
    const rows = G.rows;
    const VIEWS = [
      { id: "view", label: "Off-path view", note: "" },
      { id: "normal", label: "Surface normals", note: "The surface normals of the geometry of each method from the same viewpoint: the TSDF mesh of Vid2Sim and of SimRecon, the multi-view-stereo collision mesh of Re³Sim, and the scene of ARGO. The baseline meshes miss, thicken, or merge thin branches." },
      { id: "source", label: "Input view", note: "Each method renders the input frame from its own estimated camera. The Gaussian-splatting baselines are fitted to these frames and reproduce them more faithfully than the explicit simulator scene of ARGO." },
    ];
    const ORDER = ["argo", "vid2sim", "re3sim", "simrecon"];
    const NAME = Object.fromEntries(G.methods.map((m) => [m.id, m.name]));
    const state = { index: 0, view: "view" };
    const grid = $("#comparison-grid");
    const select = $("#scene-select");
    const datasets = $("#gallery-datasets");
    const views = $("#gallery-views");
    const thumbs = $("#scene-thumbnails");
    const dsIds = [...new Set(rows.map((r) => r.dataset))];
    const label = (r) => `${r.datasetLabel} · row ${r.row}`;

    for (const ds of dsIds) {
      const first = rows.findIndex((r) => r.dataset === ds);
      datasets.append(h("button", { type: "button", "data-ds": ds, text: rows[first].datasetLabel, onclick: () => go(first) }));
      const group = h("optgroup", { label: rows[first].datasetLabel });
      rows.forEach((r, i) => r.dataset === ds && group.append(h("option", { value: i, text: label(r) })));
      select.append(group);
    }
    for (const v of VIEWS) views.append(h("button", { type: "button", "data-view": v.id, text: v.label, onclick: () => ((state.view = v.id), render()) }));
    rows.forEach((r, i) =>
      thumbs.append(
        h("button", { class: "scene-thumb", type: "button", "aria-label": label(r), onclick: () => go(i) },
          h("img", { src: `assets/gallery/${r.id}/thumb.jpg`, alt: "", loading: "lazy", width: 240, height: 180 }),
          h("span", { text: `${r.dataset.replace("o-", "")} · row ${r.row}` })),
      ),
    );
    select.addEventListener("change", () => go(Number(select.value)));
    $("#scene-prev").addEventListener("click", () => go(state.index - 1));
    $("#scene-next").addEventListener("click", () => go(state.index + 1));
    $("#gallery-total").textContent = `${rows.length} rows · ${G.methods.length} methods`;

    function go(i) {
      state.index = (i + rows.length) % rows.length;
      render();
    }
    function card({ cls, src, name, small, alt, explore }, list) {
      const item = { src, caption: `${name} · ${small}` };
      list.push(item);
      const i = list.length - 1;
      return h("figure", { class: `comparison-card ${cls || ""}` },
        h("button", { type: "button", class: "comparison-zoom", "aria-label": `Enlarge: ${name}, ${small}`, onclick: () => lightbox.open(list, i) },
          h("img", { class: "comparison-image", src, alt, loading: "lazy" }),
          explore ? null : h("span", { class: "zoom-badge", "aria-hidden": "true", text: "⤢ Enlarge" })),
        explore ? h("button", { type: "button", class: "explore-badge", "aria-haspopup": "dialog", "aria-label": `Explore single trees of ${name} in 3D`, onclick: () => viewer3d.openTrees(explore) }, "⤢ Explore a tree in 3D") : null,
        h("figcaption", {}, h("span", { text: name }), h("small", { text: small })));
    }
    function render() {
      const r = rows[state.index];
      const v = VIEWS.find((x) => x.id === state.view);
      const base = `assets/gallery/${r.id}`;
      const list = [];
      const nodes = [];
      const place = `${r.datasetLabel}, row ${r.row}`;
      nodes.push(card({ cls: "input", src: `${base}/input.jpg`, name: r.reference ? "Input frame (simulated)" : "Input frame", small: `frame ${r.frame} of ${r.frames}`, alt: `Input frame of ${place}.` }, list));
      const in3d = r.reference && DATA.treeModels && v.id !== "source";
      for (const m of ORDER)
        nodes.push(card({ cls: m === "argo" ? "ours" : "", src: `${base}/${m}_${v.id}.jpg`, name: m === "argo" ? "ARGO (ours)" : NAME[m], small: v.label, alt: `${NAME[m]}, ${v.label.toLowerCase()}, ${place}.`, explore: in3d ? m : null }, list));
      if (v.id !== "source") {
        if (r.reference) nodes.push(card({ cls: "reference", src: `${base}/reference_${v.id}.jpg`, name: "Ground truth", small: v.label, alt: `Ground truth, ${v.label.toLowerCase()}, ${place}.`, explore: in3d ? "gt" : null }, list));
        else nodes.push(h("div", { class: "comparison-card empty" }, "Field rows have no ground-truth geometry. Orchard-sim shows the reference here."));
      }
      grid.classList.toggle("source-view", v.id === "source");
      grid.replaceChildren(...nodes);
      const note = [v.note, in3d ? "On this row, single trees of every method can be explored in 3D." : ""].filter(Boolean).join(" ");
      $("#gallery-note").textContent = note;
      $("#gallery-note").hidden = !note;
      $("#scene-facts").textContent = `${r.frames} frames · ${r.trees} trees · ${r.posts} posts${r.reference ? " · ground truth for every tree" : ""}`;
      $("#scene-count").textContent = `${state.index + 1} / ${rows.length}`;
      select.value = String(state.index);
      for (const b of $$("button", datasets)) {
        const on = b.dataset.ds === r.dataset;
        b.classList.toggle("active", on);
        b.setAttribute("aria-pressed", String(on));
      }
      for (const b of $$("button", views)) {
        const on = b.dataset.view === state.view;
        b.classList.toggle("active", on);
        b.setAttribute("aria-pressed", String(on));
      }
      $$(".scene-thumb", thumbs).forEach((b, i) => b.classList.toggle("active", i === state.index));
    }
    render();
  })();

  (() => {
    const T = DATA.tables;
    const select = $("#metric-baseline");
    const digits = { cd: 2, ospa5: 2, ospa10: 2, f1_5: 3, f1_1: 3, f1_10: 3, nc: 3 };
    const get = (path, method) => {
      const [group, key] = path.split(".");
      return [T[group][method][key], digits[key] ?? 2];
    };
    function update() {
      const b = select.value;
      for (const node of $$("[data-baseline]")) {
        const [v, d] = get(node.dataset.baseline, b);
        node.textContent = `vs. ${v.toFixed(d)}${node.dataset.unit || ""}`;
      }
      for (const node of $$("[data-argo]")) {
        const [v, d] = get(node.dataset.argo, "argo");
        node.textContent = v.toFixed(d);
      }
      $("#metric-baseline-name").textContent = T.names[b];
    }
    select.addEventListener("change", update);
    update();

    const M = T.methods;
    function table(title, sub, groups, cols) {
      const values = cols.map((c) => M.map((m) => c.get(m)));
      const best = cols.map((c, j) => {
        const vals = values[j];
        const target = c.better === "low" ? Math.min(...vals) : Math.max(...vals);
        return vals.every((x) => x === vals[0]) ? null : target;
      });
      const head1 = h("tr", {}, h("th", {}), ...groups.map((g) => h("th", { colspan: g.span, class: "group-start", text: g.label })));
      const head2 = h("tr", {}, h("th", { text: "Method" }), ...cols.map((c) => h("th", { class: c.first ? "group-start" : "", text: `${c.label} ${c.better === "low" ? "↓" : "↑"}` })));
      const body = M.map((m, i) =>
        h("tr", { class: m === "argo" ? "ours" : "" }, h("td", { text: T.names[m] }),
          ...cols.map((c, j) => h("td", { class: `${values[j][i] === best[j] ? "best" : ""} ${c.first ? "group-start" : ""}`, text: values[j][i].toFixed(c.digits) }))));
      return h("div", {}, h("h4", {}, title, h("small", { text: sub })), h("table", { class: "results-table" }, h("thead", {}, head1, head2), h("tbody", {}, ...body)));
    }
    const mae = (ds, k) => (m) => T.layout[m].mae[ds][k];
    const ren = (ds, k) => (m) => T.scene[m].render[ds][k];
    const host = $("#results-tables");
    host.append(
      table("Per-tree recovery on Orchard-sim", "30 trees, with rendering scored on the pixels of the ground-truth tree masks",
        [{ label: "Geometry", span: 4 }, { label: "Rendering", span: 3 }],
        [
          { label: "CD (cm)", get: (m) => T.tree[m].cd, digits: 2, better: "low", first: true },
          { label: "F1@1", get: (m) => T.tree[m].f1_1, digits: 3, better: "high" },
          { label: "F1@5", get: (m) => T.tree[m].f1_5, digits: 3, better: "high" },
          { label: "NC", get: (m) => T.tree[m].nc, digits: 3, better: "high" },
          { label: "PSNR*", get: (m) => T.tree[m].psnr, digits: 2, better: "high", first: true },
          { label: "SSIM*", get: (m) => T.tree[m].ssim, digits: 3, better: "high" },
          { label: "LPIPS*", get: (m) => T.tree[m].lpips, digits: 3, better: "low" },
        ]),
      table("Scene geometry and rendering", "foreground geometry on Orchard-sim, and full-frame rendering on every dataset",
        [{ label: "Foreground geometry, Orchard-sim", span: 4 }, { label: "Rendering, Orchard-sim", span: 3 }, { label: "Rendering, Orchard-sunny", span: 3 }, { label: "Rendering, Orchard-snow", span: 3 }],
        [
          { label: "CD (cm)", get: (m) => T.scene[m].cd, digits: 2, better: "low", first: true },
          { label: "F1@1", get: (m) => T.scene[m].f1_1, digits: 3, better: "high" },
          { label: "F1@5", get: (m) => T.scene[m].f1_5, digits: 3, better: "high" },
          { label: "NC", get: (m) => T.scene[m].nc, digits: 3, better: "high" },
          ...["o-sim", "o-sunny", "o-snow"].flatMap((ds) => [
            { label: "PSNR", get: ren(ds, 0), digits: 2, better: "high", first: true },
            { label: "SSIM", get: ren(ds, 1), digits: 3, better: "high" },
            { label: "LPIPS", get: ren(ds, 2), digits: 3, better: "low" },
          ]),
        ]),
      table("Row layout", "count errors over the rows of a dataset, and positions on Orchard-sim",
        [{ label: "Orchard-sunny (3 rows, 100 trees)", span: 2 }, { label: "Orchard-snow (3 rows, 98 trees)", span: 2 }, { label: "Orchard-sim (1 row, 30 trees)", span: 5 }],
        [
          { label: "Tree MAE", get: mae("o-sunny", 0), digits: 2, better: "low", first: true },
          { label: "Post MAE", get: mae("o-sunny", 1), digits: 2, better: "low" },
          { label: "Tree MAE", get: mae("o-snow", 0), digits: 2, better: "low", first: true },
          { label: "Post MAE", get: mae("o-snow", 1), digits: 2, better: "low" },
          { label: "Tree MAE", get: mae("o-sim", 0), digits: 2, better: "low", first: true },
          { label: "Post MAE", get: mae("o-sim", 1), digits: 2, better: "low" },
          { label: "OSPA@5", get: (m) => T.layout[m].ospa5, digits: 2, better: "low" },
          { label: "OSPA@10", get: (m) => T.layout[m].ospa10, digits: 2, better: "low" },
          { label: "F1@10", get: (m) => T.layout[m].f1_10, digits: 3, better: "high" },
        ]),
    );
  })();

  (() => {
    const stageHost = $("#lts-stage");
    if (!stageHost) return;
    const GROWTH = DATA.growth;
    const TL = GROWTH.timeline;
    const kindsHost = $("#lts-kinds");
    const select = $("#lts-select");
    let current = null;

    const video = (src, poster, label, extra = {}) => h("video", { muted: true, playsinline: true, loop: true, preload: "metadata", src, poster, "aria-label": label, ...extra });
    function scrubRow() {
      const range = h("input", { type: "range", min: 0, max: 6, step: 0.0333333, value: 0, "aria-label": "Time" });
      const clock = h("output", {});
      const row = h("div", { class: "simulation-controls", "aria-label": "Playback" }, range, clock);
      return { row, range, clock };
    }

    function buildSeason(ui) {
      const perSecond = TL.step * TL.fps;
      const frames = TL.frames;
      const tSet = GROWTH.petalFallT;
      const main = video("assets/growth/tree14_growth.mp4", "assets/growth/tree14_t0.jpg", "A tree grown from dormancy through harvest to the next dormancy");
      const until = String((TL.close_frames - 1) / TL.fps);
      const closeA = video("assets/growth/closeup_fruit.mp4", "assets/growth/closeup_fruit_t0.jpg", "Close-up of a flower cluster whose king flower sets a fruit", { "data-until": until });
      const closeB = video("assets/growth/closeup_bud.mp4", "assets/growth/closeup_bud_t0.jpg", "Close-up of five neighboring lateral buds", { "data-until": until });
      const tText = h("strong", {}, h("i", { text: "t" }), " = 0.00");
      const stageText = h("span", { text: "Dormant" });
      const names = ["Woody organs", "Buds", "Flowers", "Fruits"];
      const dd = names.map(() => h("dd", { text: "0" }));
      const counters = h("dl", { class: "growth-counters" }, ...names.map((n, i) => h("div", {}, h("dt", { text: n }), dd[i])));
      const range = h("input", { type: "range", min: 0, max: 4, step: TL.step, value: 0, "aria-label": "Phenological time t" });
      const axisNames = ["Dormant", "Bud break", "Bloom", "Harvest", "Dormant"];
      let sync = null;
      const axis = h("div", { class: "stage-axis" },
        ...axisNames.map((n, k) => h("button", { type: "button", style: `left:${k * 25}%`, onclick: () => sync.seek(k / perSecond - (k === 4 ? 0.02 : 0)) }, h("b", { text: n }), `t = ${k}`)));
      const view3d = DATA.models ? h("button", { class: "button secondary small view3d-button", type: "button", onclick: () => viewer3d.openStages(main.currentTime * perSecond) }, "View in 3D ", h("span", { "aria-hidden": "true", text: "⤢" })) : null;
      const root = h("div", {},
        h("div", { class: "growth-layout" },
          h("figure", { class: "growth-video" }, main, view3d),
          h("div", { class: "growth-side" },
            h("div", { class: "growth-clock" }, tText, stageText),
            counters,
            h("div", { class: "growth-closeups" },
              h("figure", {}, closeA, h("figcaption", {}, h("strong", { text: "A cluster sets a fruit" }), "The flowers open toward bloom and fall after it. The king flower sets a fruit that grows until harvest. The view is 24 cm wide.")),
              h("figure", {}, closeB, h("figcaption", {}, h("strong", { text: "Five neighboring buds" }), "At bud break each bud draws its fate: here a flower cluster, two shoots, and two buds that die (gray). The view is 15.5 cm wide."))))),
        h("div", { class: "lts-scrub" }, range, axis));
      const stageName = (t) => {
        const k = Math.round(t);
        if (Math.abs(t - k) < TL.step * 0.6) return axisNames[k];
        return `${axisNames[Math.floor(t)]} → ${axisNames[Math.floor(t) + 1].toLowerCase()}`;
      };
      sync = createSync({
        master: main,
        followers: () => [closeA, closeB],
        scale: perSecond,
        ui: { play: ui.play, restart: ui.restart, range },
        onTime: (sec) => {
          const i = clamp(Math.round(sec * TL.fps), 0, frames.length - 1);
          const f = frames[i];
          tText.replaceChildren(h("i", { text: "t" }), ` = ${f.t.toFixed(2)}`);
          stageText.textContent = stageName(f.t);
          const vals = [f.woody, f.buds, f.t < tSet ? f.flowers : 0, f.fruits];
          vals.forEach((v, k) => (dd[k].textContent = fmtInt(v)));
        },
      });
      return { root, sync };
    }

    function buildOrchard(ui) {
      const base = h("video", { class: "compare-base", muted: true, playsinline: true, loop: true, preload: "metadata", "aria-label": "The orchard at the selected stage" });
      const reveal = video("assets/glide/dormant.mp4", "assets/glide/dormant.jpg", "The dormant orchard, as reconstructed");
      const range = h("input", { class: "compare-range", type: "range", min: 0, max: 100, value: 46, "aria-label": "Reveal the dormant orchard over the grown orchard" });
      const stageLabel = h("span", { text: "Harvest" });
      const box = h("div", { class: "compare", style: "--split: 46%" }, base, h("div", { class: "compare-reveal" }, reveal),
        h("div", { class: "slider-labels", "aria-hidden": "true" }, h("span", { text: "Dormant" }), stageLabel),
        h("span", { class: "slider-seam", "aria-hidden": "true" }, h("span", { text: "‹ ›" })), range);
      const stages = h("div", { class: "segmented", role: "group", "aria-label": "Stage shown right of the divider" });
      const motion = h("button", { class: "text-button", type: "button" });
      const scrub = scrubRow();
      const root = h("div", {},
        h("div", { class: "lts-compare-bar" }, h("span", { class: "simulation-source-label", text: "Dormant, as reconstructed" }), h("span", { class: "simulation-source-vs", "aria-hidden": "true", text: "↔" }), stages, h("span", { style: "margin-left:auto" }, motion)),
        box, scrub.row);
      const sync = createSync({ master: reveal, followers: () => [base], ui: { play: ui.play, restart: ui.restart, range: scrub.range, clock: scrub.clock } });
      createStagePicker({ host: stages, base, labelEl: stageLabel, dir: "assets/glide", onChange: () => base.addEventListener("loadeddata", () => sync.follow(), { once: true }) });
      const divider = createDivider(box, range, motion);
      return { root, sync, destroy: () => divider.stop() };
    }

    function buildSecond() {
      const pics = [
        ["uncut_t0", "t = 0", "cut wood in red"], ["pruned_t0", "t = 0", "after the cut"], ["pruned_t2", "t = 2", "bloom"], ["pruned_t3", "t = 3", "harvest"],
        ["t4", "t = 4", "dormant"], ["t5", "t = 5", "bud break"], ["t6", "t = 6", "bloom"], ["t7", "t = 7", "harvest"], ["t8", "t = 8", "dormant"],
      ];
      const list = pics.map(([n, a, b]) => ({ src: `assets/growth/second_${n}.jpg`, caption: `${n.startsWith("t") ? "Second season" : "Pruning"} · ${a}, ${b}` }));
      const root = h("div", {},
        h("div", { class: "still-group-heads" }, h("span", { text: "Pruning: the three thickest primary branches are cut" }), h("span", { text: "Second season" })),
        h("div", { class: "still-strip second" }, ...pics.map(([n, a, b], i) =>
          h("figure", {}, h("button", { type: "button", style: "border:0;background:none;padding:0;cursor:zoom-in;display:block;width:100%", "aria-label": `Enlarge: ${a}, ${b}`, onclick: () => lightbox.open(list, i) },
            h("img", { src: `assets/growth/second_${n}.jpg`, alt: `The tree, ${a}, ${b}.`, loading: "lazy" })), h("figcaption", {}, h("b", { text: a }), b)))));
      return { root };
    }

    function buildClip(c) {
      return (ui) => {
        const v = video(c.src, c.poster, c.alt);
        const scrub = scrubRow();
        const shape = c.tall ? "tall" : "wide";
        const root = h("div", { class: `physics-videos single ${shape}` },
          h("figure", { class: `physics-video-card ${shape} ours` }, v,
            h("figcaption", {}, h("span", { text: c.caption }), h("span", { class: `clip-tag ${c.tagClass}`, text: c.tag }))),
          scrub.row);
        const sync = createSync({ master: v, followers: () => [], ui: { play: ui.play, restart: ui.restart, range: scrub.range, clock: scrub.clock } });
        return { root, sync };
      };
    }
    const buildBreak = buildClip({ src: "assets/physics/branch_break.mp4", poster: "assets/physics/branch_break_start.jpg",
      alt: "A tree with growing apples: a joint breaks, the branch beyond it falls to the ground, and an apple falls from its stem",
      caption: "A tree of the row, its apples growing", tag: "the joint breaks", tagClass: "warn" });
    const buildWind = buildClip({ src: "assets/physics/wind_dance.mp4", poster: "assets/physics/wind_dance_start.jpg", tall: true,
      alt: "A tree with leaves and apples in the wind: its leaves flutter in a breeze, then it sways in a strong wind that changes its direction",
      caption: "A tree at harvest, in the wind", tag: "the wind turns", tagClass: "leaf" });

    const clip = DATA.physics?.clips ?? {};
    const breakG = Math.round((clip.kgAtBreak ?? 0.21) * 100) * 10;
    const ripeN = clip.appleRetentionN ?? 2.15;
    const wind = DATA.physics?.wind ?? {};
    const strongMs = wind.strongMs ?? 18, windClipS = wind.seconds ?? 16;
    const EXAMPLES = [
      { kind: "physics", id: "break", title: "Branch break under growing apples", small: "Growing apples · 6 s", thumb: "assets/physics/branch_break_fall.jpg", build: buildBreak,
        description: `The apples of this tree grow, and their weight grows with their volume. When they reach about ${breakG} g, the most loaded joint exceeds its rupture angle and breaks, and the branch beyond it falls to the ground. Right after, a ripe apple falls from its stem.`,
        note: `For the ripe apple, the retention force of the stem is lowered from 15 N to ${ripeN} N, to simulate the stem of a ripe apple.` },
      { kind: "physics", id: "wind", title: "Wind simulation", small: `Wind up to ${strongMs} m/s · ${windClipS} s`, thumb: "assets/physics/wind_dance_wind.jpg", build: buildWind,
        description: "A tree at harvest in the wind. In a breeze its leaves flutter, then a strong wind blows from one direction after another." },
      { kind: "growth", id: "season", title: "One tree through a season", small: "t = 0 → 4", thumb: "assets/growth/tree14_t3.jpg", build: buildSeason,
        description: "A tree of Orchard-sunny, row 3, grown from its dormant state in the video (t = 0) through bud break, bloom, and harvest to the next dormant state (t = 4)." },
      { kind: "growth", id: "orchard", title: "The orchard at four stages", small: "Row 3 · eight rows", thumb: "assets/glide/bloom.jpg", build: buildOrchard,
        description: "The reconstructed row with its trees grown to bud break, bloom, and harvest, seen from one camera move. Drag the divider to compare a stage with the dormant reconstruction." },
      { kind: "growth", id: "second", title: "Pruning and second season", small: "t = 4 → 8", thumb: "assets/growth/second_t7.jpg", build: buildSecond,
        description: "Left: the remove operation on the dormant tree, grown to bloom and harvest. Right: the tree continued through a second season, in which the shoots of the first season bear buds of their own." },
    ];
    const thumbs = $("#lts-thumbnails");
    EXAMPLES.forEach((ex, i) =>
      thumbs.append(h("button", { class: "episode-thumb", type: "button", onclick: () => show(i, true) },
        h("img", { src: ex.thumb, alt: "", loading: "lazy" }), h("span", {}, ex.title, h("small", { text: `${ex.kind === "growth" ? "Growth" : "Physics"} · ${ex.small}` })))));
    select.addEventListener("change", () => show(Number(select.value), true));
    for (const b of $$("button", kindsHost)) b.addEventListener("click", () => show(EXAMPLES.findIndex((e) => e.kind === b.dataset.kind), true));

    function show(i, autoplay) {
      const ex = EXAMPLES[i];
      if (current) {
        current.sync?.pause();
        current.sync?.destroy();
        current.destroy?.();
      }
      for (const id of ["lts-play", "lts-restart"]) {
        const old = $(`#${id}`);
        old.replaceWith(old.cloneNode(true));
      }
      const play = $("#lts-play");
      play.textContent = "▶ Play";
      current = ex.build({ play, restart: $("#lts-restart") });
      $("#lts-actions").hidden = !current.sync;
      stageHost.replaceChildren(current.root);
      $("#lts-title").textContent = ex.title;
      $("#lts-description").textContent = ex.description;
      $("#lts-note").textContent = ex.note ?? "";
      $("#lts-note").hidden = !ex.note;
      select.replaceChildren(...EXAMPLES.map((e, k) => (e.kind === ex.kind ? h("option", { value: k, text: e.title, selected: k === i }) : null)));
      for (const b of $$("button", kindsHost)) {
        const on = b.dataset.kind === ex.kind;
        b.classList.toggle("active", on);
        b.setAttribute("aria-pressed", String(on));
      }
      $$(".episode-thumb", thumbs).forEach((b, k) => b.classList.toggle("active", k === i));
      if (autoplay && current.sync && !reducedMotion) current.sync.play();
    }
    show(0, false);
    if ("IntersectionObserver" in window && !reducedMotion) {
      let started = false;
      new IntersectionObserver((entries) => {
        for (const e of entries) {
          if (e.isIntersecting && !started) {
            started = true;
            current?.sync?.play();
          } else if (!e.isIntersecting && current?.sync) current.sync.pause();
        }
      }, { threshold: 0.25 }).observe(stageHost);
    }
  })();

  const viewer3d = (() => {
    const STAGES = DATA.models;
    const TREES = DATA.treeModels;
    const dialog = $("#model-dialog");
    if (!dialog || (!STAGES && !TREES)) return { openStages() {}, openTrees() {} };
    const host = $("#model-stage");
    const status = $("#model-status");
    const primary = $("#model-stages");
    const secondary = $("#model-trees");
    const readout = $("#model-readout");
    let viewer = null;
    let loading = null;
    let keep = null;
    const cache = {};
    const state = { mode: "stages", stage: null, tree: null, method: "argo" };
    function script(src) {
      return new Promise((resolve, reject) => document.head.append(h("script", { src, onload: resolve, onerror: () => reject(new Error(`cannot load ${src}`)) })));
    }
    async function url(m) {
      if (location.protocol !== "file:" && !DATA.modelsInline) return m.src;
      if (!cache[m.id]) {
        await script(`${m.src}.js`);
        const bytes = Uint8Array.from(atob(window.ARGO_MODELS[m.id]), (c) => c.charCodeAt(0));
        cache[m.id] = URL.createObjectURL(new Blob([bytes], { type: "model/gltf-binary" }));
        delete window.ARGO_MODELS[m.id];
      }
      return cache[m.id];
    }
    function webgl() {
      try {
        const c = document.createElement("canvas");
        return Boolean(c.getContext("webgl2") || c.getContext("webgl"));
      } catch (err) {
        return false;
      }
    }
    async function load(m, label, sameFrame) {
      status.hidden = false;
      if (!viewer && !webgl()) {
        status.textContent = "This browser cannot show 3D models here (WebGL is not available). The pictures and videos of the page show the same trees.";
        return;
      }
      status.textContent = `Loading ${label} (${m.megabytes.toFixed(1)} MB)…`;
      try {
        loading = loading || script("assets/vendor/model-viewer-umd.min.js");
        await loading;
        const src = await url(m);
        if (!viewer) {
          viewer = h("model-viewer", { "camera-controls": true, "touch-action": "pan-y", "shadow-intensity": "0.6", exposure: "1.05", "min-field-of-view": "6deg", "interaction-prompt": "none", alt: "A tree as a 3D model" });
          viewer.addEventListener("load", () => {
            status.hidden = true;
            if (keep) {
              viewer.cameraOrbit = keep.orbit;
              viewer.cameraTarget = keep.target;
              viewer.fieldOfView = keep.fov;
              viewer.jumpCameraToGoal();
              keep = null;
            }
          });
          viewer.addEventListener("error", () => (status.textContent = "The model could not be shown in this browser."));
          host.prepend(viewer);
        }
        keep = sameFrame && viewer.loaded ? { orbit: viewer.getCameraOrbit().toString(), target: viewer.getCameraTarget().toString(), fov: `${viewer.getFieldOfView()}deg` } : null;
        if (!keep) {
          if (state.mode === "trees") {
            viewer.cameraTarget = "0m 1.35m 0m";
            viewer.cameraOrbit = "25deg 82deg 6.8m";
          } else {
            viewer.cameraTarget = "auto auto auto";
            viewer.cameraOrbit = "20deg 82deg auto";
          }
          viewer.fieldOfView = "auto";
        }
        viewer.setAttribute("src", src);
      } catch (err) {
        status.textContent = `The 3D viewer could not be loaded (${err.message}).`;
      }
    }
    function buttons(hostEl, list, active, onpick) {
      hostEl.replaceChildren(...list.map(([id, text]) => h("button", { type: "button", class: id === active ? "active" : "", "aria-pressed": String(id === active), text, onclick: () => onpick(id) })));
      hostEl.hidden = !list.length;
    }
    function showStage(id, sameFrame) {
      const m = STAGES.find((x) => x.id === id) || STAGES[0];
      state.stage = m.id;
      buttons(primary, STAGES.map((x) => [x.id, x.label]), m.id, (x) => showStage(x, true));
      buttons(secondary, [], null, () => {});
      readout.textContent = `${fmtInt(m.triangles)} triangles · the tree file meshed by L-TreeSim, with its own procedural leaves, petals, and apples.`;
      load(m, m.label.toLowerCase(), sameFrame);
    }
    function showTree(tree, method, sameFrame) {
      state.tree = String(tree);
      state.method = method;
      const m = TREES.items[state.tree][method];
      const name = TREES.methods.find((x) => x.id === method).label;
      buttons(primary, TREES.methods.map((x) => [x.id, x.label]), method, (x) => showTree(state.tree, x, true));
      buttons(secondary, TREES.trees.map((k) => [String(k), `Tree ${k}`]), state.tree, (k) => showTree(k, state.method, false));
      readout.textContent = method === "gt"
        ? `Tree ${tree} of Orchard-sim: the ground-truth mesh that every method is scored against · ${fmtInt(m.triangles)} triangles.`
        : `${name} on tree ${tree}: Chamfer distance ${m.cd.toFixed(2)} cm · F1@5 cm ${m.f1_5.toFixed(3)} · F1@1 cm ${m.f1_1.toFixed(3)} · ${fmtInt(m.triangles)} triangles.`;
      load(m, name, sameFrame);
    }
    $("#model-close").addEventListener("click", () => dialog.close());
    dialog.addEventListener("click", (e) => {
      if (e.target === dialog) dialog.close();
    });
    return {
      openStages(t = 3) {
        if (!STAGES) return;
        state.mode = "stages";
        $("#model-eyebrow").textContent = "L-TreeSim · a tree of Orchard-sunny, row 3";
        $("#model-dialog-title").textContent = "Explore the tree in 3D";
        $("#model-note").textContent = "Drag to orbit · scroll or pinch to zoom · right-drag or two fingers to pan. Browser lighting differs from the renders.";
        if (!dialog.open) dialog.showModal();
        const near = STAGES.reduce((a, b) => (Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a), STAGES[0]);
        showStage(near.id, false);
      },
      openTrees(method = "argo") {
        if (!TREES) return;
        state.mode = "trees";
        $("#model-eyebrow").textContent = "Orchard-sim · per-tree geometry";
        $("#model-dialog-title").textContent = "Explore single trees in 3D";
        $("#model-note").textContent = "Drag to orbit · scroll or pinch to zoom. The models are the geometry that the per-tree metrics score: ARGO's tree matched to the ground-truth tree, and for each baseline the crop of its mesh in a cylinder around the tree's base. Trees 5, 15, and 25 of the 30 are chosen by their position in the row.";
        if (!dialog.open) dialog.showModal();
        showTree(state.tree || TREES.trees[1], method, false);
      },
    };
  })();
})();
