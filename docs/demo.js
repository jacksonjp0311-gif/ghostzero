import { GHOSTZERO_SHADERS } from "./shaders_bundle.js";

const HASH_SIZE = 65536;
const HASH_BYTES = HASH_SIZE * 16;
const STATE_BYTES = 256;
const UNI_BYTES = 64;
const UNI_STRIDE = 256;

const VIEW_META = {
  split_jb: { split: 1, refMode: 1, gzView: 0, left: "LEFT: Joint-Bilateral SDK (Rain Snowstorm + Glass Holes)", right: "RIGHT: GhostZero v2.0 Active (<= 1.000 pulse)" },
  split_raw: { split: 1, refMode: 0, gzView: 0, left: "LEFT: Raw 1-Pulse LiDAR (Heavy Rain + Frameless Glass)", right: "RIGHT: GhostZero v2.0 Active (<= 1.000 pulse)" },
  full_gz: { split: 0, refMode: 1, gzView: 0, left: "", right: "GHOSTZERO v2.0 ALL-WEATHER DEPTH (0.0 MB AI Weights)" },
  shaded_3d: { split: 0, refMode: 1, gzView: 4, left: "", right: "SHADED 3D PHOSPHOR (Cyan=Unfolded Glass/Puddle, Orange=2 Crossing Peds)" },
  beam_map: { split: 0, refMode: 1, gzView: 2, left: "", right: "ACTIVE BEAM STEERING (Gold=2x Wake, Cyan=2x Pole, Dark=0x Calm Skip)" },
  ghost_mask: { split: 0, refMode: 1, gzView: 3, left: "", right: "UNFOLDED BARRIER OVERLAY (Cyan=Glass/Puddle, Violet=Dynamic Wake)" },
  err_map: { split: 1, refMode: 1, gzView: 1, left: "LEFT: Joint-Bilateral 1.5m Lethal Error (Rain + Glass)", right: "RIGHT: GhostZero v2.0 1.5m Error (31x Glass / 24x Rain Cut)" },
};

const canvas = document.getElementById("gpuCanvas");
const canvasBox = document.getElementById("canvasBox");
const tagLeft = document.getElementById("tagLeft");
const tagRight = document.getElementById("tagRight");
const hudPulse = document.getElementById("hudPulse");
const hudFps = document.getElementById("hudFps");
const hudAdapter = document.getElementById("hudAdapter");
const kvFrame = document.getElementById("kvFrame");
const kvPulse = document.getElementById("kvPulse");
const kvDisocc = document.getElementById("kvDisocc");
const kvEdge = document.getElementById("kvEdge");
const kvRain = document.getElementById("kvRain");
const kvSkip = document.getElementById("kvSkip");
const splitSlider = document.getElementById("splitSlider");
const splitVal = document.getElementById("splitVal");
const resSelect = document.getElementById("resSelect");
const btnPlay = document.getElementById("btnPlay");
const btnReset = document.getElementById("btnReset");
const btnRain = document.getElementById("btnRain");
const btnFglass = document.getElementById("btnFglass");
const fallback = document.getElementById("fallback");
const fallbackMsg = document.getElementById("fallbackMsg");

window.__ghostzeroStatus = {
  ready: false,
  error: null,
  version: "2.0.0",
  frameIdx: 0,
  width: 960,
  height: 540,
  fps: 0,
  meanPulses: 1.0,
  passFlags: 3,
  viewKey: "split_jb",
  adapter: "init",
};

function showFallback(msg) {
  fallback.style.display = "flex";
  fallbackMsg.textContent = msg;
  window.__ghostzeroStatus.error = msg;
}

async function main() {
  if (!navigator.gpu) {
    showFallback("navigator.gpu is unavailable in this browser. Open in Chrome 113+ or Edge 113+ with WebGPU enabled.");
    return;
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) {
    showFallback("No WebGPU GPU adapter found.");
    return;
  }
  const device = await adapter.requestDevice();
  const ctx = canvas.getContext("webgpu");
  const format = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, alphaMode: "opaque" });

  let adapterLabel = "WebGPU Hardware GPU";
  try {
    const info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : null);
    if (info) {
      adapterLabel = [info.description || info.device || info.vendor || "WebGPU GPU", info.architecture || ""]
        .filter(Boolean)
        .join(" ");
    }
  } catch (_) {}
  hudAdapter.textContent = `Live WebGPU: ${adapterLabel}`;
  window.__ghostzeroStatus.adapter = adapterLabel;

  const mkMod = (label, code) => device.createShaderModule({ label, code });
  const m0 = mkMod("pass0", GHOSTZERO_SHADERS.pass0);
  const m1 = mkMod("pass1", GHOSTZERO_SHADERS.pass1);
  const m2 = mkMod("pass2", GHOSTZERO_SHADERS.pass2);
  const m3 = mkMod("pass3", GHOSTZERO_SHADERS.pass3);
  const m4 = mkMod("pass4", GHOSTZERO_SHADERS.pass4);
  const m5 = mkMod("pass5", GHOSTZERO_SHADERS.pass5);
  const mPres = mkMod("present", GHOSTZERO_SHADERS.present);

  const mkComp = (label, module, entryPoint) =>
    device.createComputePipelineAsync({ label, layout: "auto", compute: { module, entryPoint } });

  const [
    p0Clear,
    p0Splat,
    p0Budget,
    p1Acquire,
    p1Finalize,
    p2Detect,
    p2Unfold,
    p3Decay,
    p3Temporal,
    p4Wltr,
    p5Viz,
    pPresent,
  ] = await Promise.all([
    mkComp("p0Clear", m0, "main_clear"),
    mkComp("p0Splat", m0, "main_splat"),
    mkComp("p0Budget", m0, "main_budget"),
    mkComp("p1Acquire", m1, "main"),
    mkComp("p1Finalize", m1, "main_finalize_state"),
    mkComp("p2Detect", m2, "main_detect"),
    mkComp("p2Unfold", m2, "main_unfold"),
    mkComp("p3Decay", m3, "main_hash_decay"),
    mkComp("p3Temporal", m3, "main"),
    mkComp("p4Wltr", m4, "main"),
    mkComp("p5Viz", m5, "main"),
    device.createRenderPipelineAsync({
      label: "present",
      layout: "auto",
      vertex: { module: mPres, entryPoint: "vs_main" },
      fragment: { module: mPres, entryPoint: "fs_main", targets: [{ format }] },
      primitive: { topology: "triangle-list" },
    }),
  ]);

  let width = 960;
  let height = 540;
  let bufs = null;
  let frameIdx = 0;
  let simTime = 0.0;
  let pSkip = 0.68;
  let playing = true;
  let rainOn = true;
  let fglassOn = true;
  let passFlags = 3;
  let camYaw = 0.0;
  let camPitch = 0.0;
  let camDist = 0.0;
  let splitX = 0.5;
  let viewKey = "split_jb";
  let stateReadPending = false;
  let lastDisocc = 0;
  let lastEdge = 0;
  let lastRain = 0;
  let lastPulses = 1.0;

  function destroyBufs() {
    if (!bufs) return;
    for (const b of bufs.all) b.destroy();
    bufs = null;
  }

  function allocBufs(w, h) {
    destroyBufs();
    width = w;
    height = h;
    canvas.width = w;
    canvas.height = h;
    window.__ghostzeroStatus.width = w;
    window.__ghostzeroStatus.height = h;

    const px = w * h;
    const v4 = px * 16;
    const u32 = px * 4;
    const ST = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;

    const mk = (size, usage = ST) => device.createBuffer({ size, usage });
    const uni = mk(UNI_STRIDE * 4, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const presUni = mk(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const depthMeta = [mk(v4), mk(v4)];
    const depthRef = mk(v4);
    const predZ = mk(u32);
    const oldDyn = mk(u32);
    const sceneState = mk(STATE_BYTES);
    const stateRead = mk(STATE_BYTES, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const pulsesPred = mk(v4);
    const rawSensor = mk(v4);
    const gtBuf = mk(v4);
    const ghostCls = mk(v4);
    const unfolded = mk(v4);
    const tempFilt = mk(v4);
    const worldHash = mk(HASH_BYTES);
    const outGz = mk(v4);
    const outRef = mk(v4);

    const all = [
      uni, presUni, depthMeta[0], depthMeta[1], depthRef, predZ, oldDyn, sceneState,
      stateRead, pulsesPred, rawSensor, gtBuf, ghostCls, unfolded, tempFilt, worldHash, outGz, outRef,
    ];

    const uSlot = (s) => ({ buffer: uni, offset: s * UNI_STRIDE, size: UNI_BYTES });
    const mkBg = (pipe, entries) =>
      device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: entries.map(([binding, resource]) => ({
          binding,
          resource: resource.buffer ? resource : { buffer: resource },
        })),
      });

    // Exact GhostZero v2.0 per-entry-point auto-layout bindings (<= 5 storage buffers/pass!)
    const bg0Clear = mkBg(p0Clear, [[0, uSlot(0)], [2, predZ], [3, oldDyn], [4, sceneState]]);
    const bg0Splat = [0, 1].map((prv) =>
      mkBg(p0Splat, [[0, uSlot(0)], [1, depthMeta[prv]], [2, predZ], [3, oldDyn]])
    );
    const bg0Budget = mkBg(p0Budget, [[0, uSlot(0)], [2, predZ], [3, oldDyn], [4, sceneState], [5, pulsesPred]]);
    const bg1Acq = mkBg(p1Acquire, [[0, uSlot(0)], [1, pulsesPred], [2, rawSensor], [3, gtBuf], [4, sceneState]]);
    const bg1Fin = mkBg(p1Finalize, [[0, uSlot(0)], [4, sceneState]]);
    const bg2Det = mkBg(p2Detect, [[0, uSlot(0)], [1, rawSensor], [2, pulsesPred], [3, sceneState], [4, ghostCls]]);
    const bg2Unf = mkBg(p2Unfold, [[0, uSlot(0)], [1, rawSensor], [3, sceneState], [4, ghostCls], [5, unfolded]]);
    const bg3Dec = mkBg(p3Decay, [[5, worldHash]]);
    const bg3Tmp = [0, 1].map((prv) =>
      mkBg(p3Temporal, [[0, uSlot(0)], [1, unfolded], [2, depthMeta[prv]], [4, tempFilt], [5, worldHash]])
    );
    const bg4Gz = [0, 1].map((cur) =>
      mkBg(p4Wltr, [[0, uSlot(0)], [1, tempFilt], [2, rawSensor], [3, depthMeta[1 - cur]], [4, depthMeta[cur]]])
    );
    const bg4Ref = [0, 1].map((cur) =>
      mkBg(p4Wltr, [[0, uSlot(1)], [1, tempFilt], [2, rawSensor], [3, depthMeta[1 - cur]], [4, depthRef]])
    );
    const bg5Gz = [0, 1].map((cur) =>
      mkBg(p5Viz, [[0, uSlot(0)], [1, depthMeta[cur]], [2, gtBuf], [3, pulsesPred], [4, outGz]])
    );
    const bg5Ref = mkBg(p5Viz, [[0, uSlot(1)], [1, depthRef], [2, gtBuf], [3, pulsesPred], [4, outRef]]);
    const bgPres = mkBg(pPresent, [[0, presUni], [1, outGz], [2, outRef]]);

    bufs = {
      all, uni, presUni, sceneState, stateRead,
      bg0Clear, bg0Splat, bg0Budget, bg1Acq, bg1Fin, bg2Det, bg2Unf, bg3Dec, bg3Tmp,
      bg4Gz, bg4Ref, bg5Gz, bg5Ref, bgPres,
    };
    frameIdx = 0;
    simTime = 0.0;
    pSkip = 0.68;
    stateReadPending = false;
  }

  function writeUniformSlot(slot, mode, viewMode, dtStep) {
    const ab = new ArrayBuffer(UNI_BYTES);
    const dv = new DataView(ab);
    dv.setUint32(0, width, true);
    dv.setUint32(4, height, true);
    dv.setUint32(8, frameIdx, true);
    dv.setUint32(12, mode, true);
    dv.setFloat32(16, simTime, true);
    dv.setFloat32(20, dtStep, true);
    dv.setFloat32(24, pSkip, true);
    dv.setUint32(28, viewMode, true);
    dv.setFloat32(32, camYaw, true);
    dv.setFloat32(36, camPitch, true);
    dv.setFloat32(40, camDist, true);
    dv.setFloat32(44, splitX, true);
    dv.setUint32(48, passFlags, true);
    device.queue.writeBuffer(bufs.uni, slot * UNI_STRIDE, ab);
  }

  function updateTags() {
    const m = VIEW_META[viewKey];
    if (m.split) {
      tagLeft.style.display = "block";
      tagLeft.textContent = m.left;
    } else {
      tagLeft.style.display = "none";
    }
    tagRight.textContent = m.right;
  }

  function syncFlags() {
    passFlags = (rainOn ? 1 : 0) | (fglassOn ? 2 : 0);
    window.__ghostzeroStatus.passFlags = passFlags;
    btnRain.classList.toggle("on", rainOn);
    btnRain.textContent = rainOn ? "Heavy Rain: ON" : "Heavy Rain: OFF";
    btnFglass.classList.toggle("on", fglassOn);
    btnFglass.textContent = fglassOn ? "4D Radar Glass: ON" : "4D Radar Glass: OFF";
  }

  btnRain.addEventListener("click", () => {
    rainOn = !rainOn;
    syncFlags();
  });
  btnFglass.addEventListener("click", () => {
    fglassOn = !fglassOn;
    syncFlags();
  });

  document.getElementById("viewBtns").addEventListener("click", (e) => {
    const btn = e.target.closest("button.mode-btn");
    if (!btn) return;
    document.querySelectorAll("button.mode-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    viewKey = btn.dataset.view;
    window.__ghostzeroStatus.viewKey = viewKey;
    updateTags();
  });

  splitSlider.addEventListener("input", () => {
    splitX = Number(splitSlider.value) / 100.0;
    splitVal.textContent = `${splitSlider.value}%`;
  });

  resSelect.addEventListener("change", () => {
    const [rw, rh] = resSelect.value.split("x").map(Number);
    allocBufs(rw, rh);
  });

  btnPlay.addEventListener("click", () => {
    playing = !playing;
    btnPlay.textContent = playing ? "Pause Rover" : "Resume Rover";
  });

  btnReset.addEventListener("click", () => {
    camYaw = 0.0;
    camPitch = 0.0;
    camDist = 0.0;
    simTime = 0.0;
    frameIdx = 0;
  });

  let dragging = false;
  let lastMx = 0;
  let lastMy = 0;
  canvasBox.addEventListener("pointerdown", (e) => {
    dragging = true;
    lastMx = e.clientX;
    lastMy = e.clientY;
    canvasBox.setPointerCapture(e.pointerId);
  });
  canvasBox.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    const dx = e.clientX - lastMx;
    const dy = e.clientY - lastMy;
    lastMx = e.clientX;
    lastMy = e.clientY;
    camYaw = Math.max(-0.55, Math.min(0.55, camYaw - dx * 0.003));
    camPitch = Math.max(-0.28, Math.min(0.28, camPitch - dy * 0.0025));
  });
  canvasBox.addEventListener("pointerup", () => { dragging = false; });
  canvasBox.addEventListener("wheel", (e) => {
    e.preventDefault();
    camDist = Math.max(-2.2, Math.min(2.2, camDist + e.deltaY * 0.002));
  }, { passive: false });

  allocBufs(960, 540);
  syncFlags();
  updateTags();
  window.__ghostzeroStatus.ready = true;

  let fpsFrames = 0;
  let fpsT0 = performance.now();

  function tick() {
    const dtStep = playing ? 0.16 : 0.0;
    if (playing) {
      simTime += dtStep;
      if (simTime > 12.5) {
        simTime = 0.0;
        frameIdx = 0;
      }
    }

    const vm = VIEW_META[viewKey];
    const cur = frameIdx & 1;
    const prv = 1 - cur;
    const wx = Math.ceil(width / 8);
    const wy = Math.ceil(height / 8);

    writeUniformSlot(0, 4, vm.gzView, dtStep);
    if (vm.split) {
      writeUniformSlot(1, vm.refMode, vm.gzView === 1 ? 1 : 0, dtStep);
    }

    const presAb = new ArrayBuffer(32);
    const pdv = new DataView(presAb);
    pdv.setUint32(0, width, true);
    pdv.setUint32(4, height, true);
    pdv.setUint32(8, vm.split, true);
    pdv.setFloat32(16, splitX, true);
    device.queue.writeBuffer(bufs.presUni, 0, presAb);

    const enc = device.createCommandEncoder();
    const runC = (pipe, bg, x, y) => {
      const cp = enc.beginComputePass();
      cp.setPipeline(pipe);
      cp.setBindGroup(0, bg);
      cp.dispatchWorkgroups(x, y, 1);
      cp.end();
    };

    runC(p0Clear, bufs.bg0Clear, wx, wy);
    runC(p0Splat, bufs.bg0Splat[prv], wx, wy);
    runC(p0Budget, bufs.bg0Budget, wx, wy);
    runC(p1Acquire, bufs.bg1Acq, wx, wy);
    runC(p1Finalize, bufs.bg1Fin, 1, 1);
    runC(p2Detect, bufs.bg2Det, wx, wy);
    runC(p2Unfold, bufs.bg2Unf, wx, wy);
    runC(p3Decay, bufs.bg3Dec, HASH_SIZE / 64, 1);
    runC(p3Temporal, bufs.bg3Tmp[prv], wx, wy);
    runC(p4Wltr, bufs.bg4Gz[cur], wx, wy);
    runC(p5Viz, bufs.bg5Gz[cur], wx, wy);

    if (vm.split) {
      runC(p4Wltr, bufs.bg4Ref[cur], wx, wy);
      runC(p5Viz, bufs.bg5Ref, wx, wy);
    }

    const doReadState = !stateReadPending && (frameIdx % 4 === 0);
    if (doReadState) {
      enc.copyBufferToBuffer(bufs.sceneState, 0, bufs.stateRead, 0, STATE_BYTES);
    }

    const texView = ctx.getCurrentTexture().createView();
    const rp = enc.beginRenderPass({
      colorAttachments: [{
        view: texView,
        loadOp: "clear",
        storeOp: "store",
        clearValue: { r: 0.01, g: 0.02, b: 0.05, a: 1.0 },
      }],
    });
    rp.setPipeline(pPresent);
    rp.setBindGroup(0, bufs.bgPres);
    rp.draw(3, 1, 0, 0);
    rp.end();

    device.queue.submit([enc.finish()]);

    if (doReadState) {
      stateReadPending = true;
      const sr = bufs.stateRead;
      const pxTot = width * height;
      sr.mapAsync(GPUMapMode.READ).then(() => {
        if (!bufs || bufs.stateRead !== sr) return;
        const arr = new Uint32Array(sr.getMappedRange());
        const totP = arr[0];
        lastDisocc = arr[1];
        lastEdge = arr[2];
        const calm = arr[3];
        lastRain = arr[15];
        sr.unmap();
        stateReadPending = false;
        lastPulses = totP / Math.max(1, pxTot);
        if (calm > 100) {
          const ff = (1.0 * lastDisocc + 1.0 * lastEdge + lastRain) / calm;
          pSkip = Math.max(0.10, Math.min(0.95, 0.65 * (pSkip + 1.50 * (lastPulses - 0.945)) + 0.35 * (ff * 1.45)));
        }
        hudPulse.textContent = `${lastPulses.toFixed(4)} / px`;
        kvPulse.textContent = lastPulses.toFixed(4);
        kvDisocc.textContent = String(lastDisocc);
        kvEdge.textContent = String(lastEdge);
        kvRain.textContent = String(lastRain);
        kvSkip.textContent = pSkip.toFixed(3);
        window.__ghostzeroStatus.meanPulses = Number(lastPulses.toFixed(4));
      }).catch(() => {
        stateReadPending = false;
      });
    }

    frameIdx += 1;
    kvFrame.textContent = String(frameIdx);
    window.__ghostzeroStatus.frameIdx = frameIdx;

    fpsFrames += 1;
    const now = performance.now();
    if (now - fpsT0 >= 500) {
      const fps = (fpsFrames * 1000) / (now - fpsT0);
      hudFps.textContent = `${fps.toFixed(0)} FPS`;
      window.__ghostzeroStatus.fps = Number(fps.toFixed(1));
      fpsFrames = 0;
      fpsT0 = now;
    }

    requestAnimationFrame(tick);
  }

  requestAnimationFrame(tick);
}

main().catch((err) => showFallback(`WebGPU runtime error: ${err && err.message ? err.message : String(err)}`));
