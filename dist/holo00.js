(() => {
  const canvas = document.querySelector("#holo-canvas");
  if (!canvas) return;

  const gl =
    canvas.getContext("webgl2", { alpha: true, antialias: true, powerPreference: "low-power", premultipliedAlpha: true }) ||
    canvas.getContext("webgl", { alpha: true, antialias: true, powerPreference: "low-power", premultipliedAlpha: true });

  if (!gl) {
    canvas.hidden = true;
    document.documentElement.dataset.holo = "fallback";
    return;
  }

  document.documentElement.dataset.holo = "webgl";

  // ---------------------------------------------------------------------------
  // Shaders (GLSL ES 1.00 — compatible with both WebGL2 and WebGL1)
  // ---------------------------------------------------------------------------
  const LINE_VS = `
    precision highp float;
    attribute vec3 aPos;
    attribute float aZone;
    attribute float aWeight;

    uniform mat4 uMVP;
    uniform float uTime;
    uniform float uScanY;
    uniform float uTransAm;
    uniform float uFloatY;

    varying float vDepth;
    varying float vZone;
    varying float vWeight;
    varying float vScan;
    varying float vY;

    void main() {
      vec3 p = aPos;
      // Subtle zero-G holographic levitation & micro harmonic breathe
      p.y += uFloatY;
      float breathe = sin(uTime * 1.35 + p.y * 2.8) * 0.0022;
      p.xz *= (1.0 + breathe);

      vec4 clip = uMVP * vec4(p, 1.0);
      gl_Position = clip;

      vDepth = clip.w;
      vZone = aZone;
      vWeight = aWeight;
      vY = p.y;

      // Primary sharp holographic scanner band + secondary trailing harmonic
      float dScan = p.y - uScanY;
      float lead = exp(-pow(dScan * 14.5, 2.0));
      float trail = smoothstep(-0.42, 0.0, dScan) * smoothstep(0.05, -0.01, dScan) * 0.55;
      vScan = clamp(lead + trail, 0.0, 1.35);
    }
  `;

  const LINE_FS = `
    precision highp float;
    uniform float uTime;
    uniform float uTransAm;
    uniform float uFocusDim;

    varying float vDepth;
    varying float vZone;
    varying float vWeight;
    varying float vScan;
    varying float vY;

    void main() {
      // Pure Trans-AM hollow pink hologram palette (zero opaque blue/white plastic)
      vec3 roseDeep = vec3(0.84, 0.14, 0.48);
      vec3 transPink = vec3(1.00, 0.34, 0.68);
      vec3 sakuraGlow = vec3(1.00, 0.72, 0.88);
      vec3 whiteHot = vec3(1.00, 0.94, 0.98);

      vec3 col = roseDeep;
      float zoneBoost = 0.76;
      if (vZone > 3.5) {
        // Twin GN Drives
        col = mix(transPink, sakuraGlow, 0.58 + 0.25 * uTransAm);
        zoneBoost = 1.28;
      } else if (vZone > 2.5) {
        // GN Condensers & Optical Eyes
        col = mix(sakuraGlow, whiteHot, 0.62);
        zoneBoost = 1.36;
      } else if (vZone > 1.5) {
        // Feature edges (Double V-fin, crest, chest prow, binder edges)
        col = mix(transPink, sakuraGlow, 0.42);
        zoneBoost = 1.08;
      } else if (vZone > 0.5) {
        // Armor contour lines
        col = mix(roseDeep, transPink, 0.62);
        zoneBoost = 0.84;
      }

      // Fine horizontal holographic scanline shimmer
      float scanLines = 0.84 + 0.16 * sin(vY * 130.0 - uTime * 4.2);

      // Depth attenuation keeps hollow 3D wireframe translucent and readable
      float depthFade = clamp(1.38 - vDepth * 0.30, 0.20, 1.0);

      // Scanner wave illuminates lines in sakura-white as it sweeps across the suit
      col = mix(col, whiteHot, clamp(vScan * 0.66, 0.0, 0.86));
      float transBoost = 1.0 + uTransAm * 0.36;
      float alpha = vWeight * zoneBoost * depthFade * scanLines * (0.44 + vScan * 0.58) * transBoost * uFocusDim;
      alpha = clamp(alpha, 0.06, 0.96);

      gl_FragColor = vec4(col * alpha, alpha);
    }
  `;

  const POINT_VS = `
    precision highp float;
    attribute vec3 aPos;
    attribute vec3 aNormal;
    attribute float aZone;
    attribute float aWeight;
    attribute float aSeed;

    uniform mat4 uMVP;
    uniform vec3 uCamPos;
    uniform float uTime;
    uniform float uScanY;
    uniform float uTransAm;
    uniform float uFloatY;
    uniform float uPixelRatio;
    uniform float uViewScale;

    varying float vZone;
    varying float vWeight;
    varying float vScan;
    varying float vAlpha;
    varying float vSpark;

    void main() {
      vec3 p = aPos;
      vec3 n = normalize(aNormal + vec3(0.0001));
      float phase = aSeed * 6.2831853;

      // Living organic micro-flow & breathing contour displacement
      float flowT = uTime * (0.95 + uTransAm * 0.45);
      vec3 swirl = vec3(
        sin(flowT * 1.15 + phase + p.y * 4.5),
        cos(flowT * 0.88 + phase * 1.3 + p.x * 4.2),
        sin(flowT * 1.05 + phase * 1.7 + p.z * 4.0)
      );

      // Gentle breathing pulse & periodic micro-dispersion / re-coalescence wave
      float pulseWave = pow(max(0.0, sin(p.y * 2.2 - uTime * 0.85 + aSeed * 2.6)), 6.0);
      float driftAmp = 0.0038 + pulseWave * (0.014 + uTransAm * 0.012);
      p += swirl * (0.0032 + uTransAm * 0.0018) + n * driftAmp;

      // Twin GN Drives (zone 4): ~36% of particles stream gracefully outward & upward!
      float streamFade = 1.0;
      float isStream = step(0.64, aSeed) * step(3.5, aZone);
      if (isStream > 0.5) {
        float life = fract(uTime * (0.34 + uTransAm * 0.22) + aSeed * 3.71);
        float ease = life * (1.25 - 0.25 * life);
        vec3 streamDir = normalize(n * 0.72 + vec3(sign(aPos.x) * 0.42, 0.58, -0.22));
        vec3 curl = vec3(
          sin(life * 7.5 + phase) * 0.05,
          life * 0.14,
          cos(life * 6.2 + phase) * 0.05
        );
        p += streamDir * (ease * (0.32 + uTransAm * 0.16)) + curl * ease;
        streamFade = smoothstep(0.0, 0.12, life) * (1.0 - smoothstep(0.45, 1.0, life));
      }

      p.y += uFloatY;

      vec4 clip = uMVP * vec4(p, 1.0);
      gl_Position = clip;

      // Fresnel rim enhancement so silhouette edges glow like pure holographic light
      vec3 viewDir = normalize(uCamPos - p);
      float rim = 1.0 - abs(dot(n, viewDir));
      float fresnel = 0.46 + 0.64 * pow(clamp(rim, 0.0, 1.0), 1.45);

      // Scanner wave ignition
      float dScan = p.y - uScanY;
      float scanPeak = exp(-pow(dScan * 12.0, 2.0));
      float scanTrail = smoothstep(-0.38, 0.0, dScan) * smoothstep(0.06, -0.01, dScan) * 0.45;
      float scan = clamp(scanPeak + scanTrail, 0.0, 1.25);

      float depthFade = clamp(1.36 - clip.w * 0.28, 0.22, 1.0);
      float twinkle = 0.74 + 0.26 * sin(uTime * 2.8 + phase * 3.1);

      float baseSize = 2.65;
      if (aZone > 3.5) baseSize = 3.55;
      else if (aZone > 2.5) baseSize = 3.75;
      else if (aZone > 1.5) baseSize = 3.10;

      float perspSize = (baseSize * (0.82 + aWeight * 0.54) + scan * 2.15 + isStream * 1.45) * uViewScale * uPixelRatio / max(clip.w, 0.45);
      gl_PointSize = clamp(perspSize, 1.45, 12.5 * uPixelRatio);

      vZone = aZone;
      vWeight = aWeight;
      vScan = scan;
      vSpark = twinkle * (0.5 + 0.5 * isStream);
      vAlpha = aWeight * fresnel * depthFade * twinkle * streamFade;
    }
  `;

  const POINT_FS = `
    precision highp float;
    uniform float uTransAm;
    uniform float uFocusDim;

    varying float vZone;
    varying float vWeight;
    varying float vScan;
    varying float vAlpha;
    varying float vSpark;

    void main() {
      vec2 uv = gl_PointCoord - vec2(0.5);
      float d2 = dot(uv, uv);
      if (d2 > 0.25) discard;

      // Soft luminous pin-core + Gaussian sakura halo (never boxy)
      float halo = exp(-d2 * 18.0);
      float core = exp(-d2 * 64.0);
      float shape = halo * 0.72 + core * 0.68;

      vec3 deepPink = vec3(0.92, 0.18, 0.56);
      vec3 transPink = vec3(1.00, 0.40, 0.74);
      vec3 sakura = vec3(1.00, 0.76, 0.90);
      vec3 whiteHot = vec3(1.00, 0.95, 0.98);

      vec3 col = mix(deepPink, transPink, 0.55);
      float boost = 0.78;
      if (vZone > 3.5) {
        col = mix(transPink, sakura, 0.62);
        boost = 1.15;
      } else if (vZone > 2.5) {
        col = mix(sakura, whiteHot, 0.65);
        boost = 1.24;
      } else if (vZone > 1.5) {
        col = mix(transPink, sakura, 0.46);
        boost = 1.02;
      }

      col = mix(col, whiteHot, clamp(core * 0.48 + vScan * 0.60 + vSpark * 0.18, 0.0, 0.90));
      float alpha = shape * vAlpha * boost * (0.68 + vScan * 0.58) * (1.0 + uTransAm * 0.36) * uFocusDim;
      alpha = clamp(alpha, 0.0, 0.98);

      gl_FragColor = vec4(col * alpha, alpha);
    }
  `;

  // Ambient floating GN Particles (subtle orbital space depth — emerald glints in standby, pure sakura-pink in Trans-AM)
  const AMBIENT_VS = `
    precision highp float;
    attribute vec3 aPos;
    attribute float aSeed;

    uniform mat4 uMVP;
    uniform float uTime;
    uniform float uTransAm;
    uniform float uPixelRatio;

    varying float vSeed;
    varying float vAlpha;

    void main() {
      vec3 p = aPos;
      float phase = aSeed * 6.2831853;
      // Slow upward drift along orbital elevator axis + gentle swirl
      p.y = mod(p.y + uTime * (0.045 + aSeed * 0.04) + 1.6, 3.2) - 1.6;
      p.x += sin(uTime * 0.35 + phase) * 0.12;
      p.z += cos(uTime * 0.28 + phase * 1.4) * 0.12;

      vec4 clip = uMVP * vec4(p, 1.0);
      gl_Position = clip;

      float pulse = 0.45 + 0.55 * sin(uTime * 1.7 + phase * 2.3);
      float edgeFade = smoothstep(1.6, 1.1, abs(p.y));
      gl_PointSize = clamp((2.6 + aSeed * 3.4) * uPixelRatio / max(clip.w, 0.6), 1.4, 8.0 * uPixelRatio);

      vSeed = aSeed;
      vAlpha = pulse * edgeFade * clamp(1.2 - clip.w * 0.18, 0.15, 0.85);
    }
  `;

  const AMBIENT_FS = `
    precision highp float;
    uniform float uTransAm;
    varying float vSeed;
    varying float vAlpha;

    void main() {
      vec2 uv = gl_PointCoord - vec2(0.5);
      float d2 = dot(uv, uv);
      if (d2 > 0.25) discard;
      float shape = exp(-d2 * 22.0);

      // Subtle emerald GN dust specks mixed with Trans-AM sakura pink; fully Trans-AM pink when active!
      vec3 gnTeal = vec3(0.16, 0.92, 0.68);
      vec3 transPink = vec3(1.00, 0.42, 0.76);
      vec3 sakura = vec3(1.00, 0.82, 0.92);

      float tealMask = smoothstep(0.72, 0.92, vSeed) * (1.0 - uTransAm * 0.88);
      vec3 col = mix(mix(transPink, sakura, fract(vSeed * 7.3)), gnTeal, tealMask);
      float alpha = shape * vAlpha * (0.34 + uTransAm * 0.20);
      gl_FragColor = vec4(col * alpha, alpha);
    }
  `;

  // ---------------------------------------------------------------------------
  // Minimal 3D Matrix Math (column-major Float32Array)
  // ---------------------------------------------------------------------------
  function compileShader(type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(shader);
      gl.deleteShader(shader);
      throw new Error(`WebGL shader compile failed: ${log}`);
    }
    return shader;
  }

  function createProgram(vsSource, fsSource) {
    const vs = compileShader(gl.VERTEX_SHADER, vsSource);
    const fs = compileShader(gl.FRAGMENT_SHADER, fsSource);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(prog);
      gl.deleteProgram(prog);
      throw new Error(`WebGL program link failed: ${log}`);
    }
    return prog;
  }

  function mat4Perspective(out, fovyRad, aspect, near, far) {
    const f = 1.0 / Math.tan(fovyRad * 0.5);
    const nf = 1.0 / (near - far);
    out.fill(0);
    out[0] = f / aspect;
    out[5] = f;
    out[10] = (far + near) * nf;
    out[11] = -1;
    out[14] = 2 * far * near * nf;
    return out;
  }

  function mat4LookAt(out, eye, target, up) {
    let zx = eye[0] - target[0];
    let zy = eye[1] - target[1];
    let zz = eye[2] - target[2];
    let len = Math.hypot(zx, zy, zz) || 1;
    zx /= len; zy /= len; zz /= len;

    let xx = up[1] * zz - up[2] * zy;
    let xy = up[2] * zx - up[0] * zz;
    let xz = up[0] * zy - up[1] * zx;
    len = Math.hypot(xx, xy, xz) || 1;
    xx /= len; xy /= len; xz /= len;

    const yx = zy * xz - zz * xy;
    const yy = zz * xx - zx * xz;
    const yz = zx * xy - zy * xx;

    out[0] = xx; out[1] = yx; out[2] = zx; out[3] = 0;
    out[4] = xy; out[5] = yy; out[6] = zy; out[7] = 0;
    out[8] = xz; out[9] = yz; out[10] = zz; out[11] = 0;
    out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
    out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
    out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
    out[15] = 1;
    return out;
  }

  function mat4Multiply(out, a, b) {
    for (let col = 0; col < 4; col++) {
      const b0 = b[col * 4];
      const b1 = b[col * 4 + 1];
      const b2 = b[col * 4 + 2];
      const b3 = b[col * 4 + 3];
      out[col * 4] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
      out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
      out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
      out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
    }
    return out;
  }

  // ---------------------------------------------------------------------------
  // Compile GPU Programs
  // ---------------------------------------------------------------------------
  let lineProg;
  let pointProg;
  let ambientProg;
  try {
    lineProg = createProgram(LINE_VS, LINE_FS);
    pointProg = createProgram(POINT_VS, POINT_FS);
    ambientProg = createProgram(AMBIENT_VS, AMBIENT_FS);
  } catch (err) {
    console.warn("GN-0000 WebGL hologram unavailable:", err);
    canvas.hidden = true;
    document.documentElement.dataset.holo = "fallback";
    return;
  }

  const lineLoc = {
    aPos: gl.getAttribLocation(lineProg, "aPos"),
    aZone: gl.getAttribLocation(lineProg, "aZone"),
    aWeight: gl.getAttribLocation(lineProg, "aWeight"),
    uMVP: gl.getUniformLocation(lineProg, "uMVP"),
    uTime: gl.getUniformLocation(lineProg, "uTime"),
    uScanY: gl.getUniformLocation(lineProg, "uScanY"),
    uTransAm: gl.getUniformLocation(lineProg, "uTransAm"),
    uFloatY: gl.getUniformLocation(lineProg, "uFloatY"),
    uFocusDim: gl.getUniformLocation(lineProg, "uFocusDim"),
  };

  const pointLoc = {
    aPos: gl.getAttribLocation(pointProg, "aPos"),
    aNormal: gl.getAttribLocation(pointProg, "aNormal"),
    aZone: gl.getAttribLocation(pointProg, "aZone"),
    aWeight: gl.getAttribLocation(pointProg, "aWeight"),
    aSeed: gl.getAttribLocation(pointProg, "aSeed"),
    uMVP: gl.getUniformLocation(pointProg, "uMVP"),
    uCamPos: gl.getUniformLocation(pointProg, "uCamPos"),
    uTime: gl.getUniformLocation(pointProg, "uTime"),
    uScanY: gl.getUniformLocation(pointProg, "uScanY"),
    uTransAm: gl.getUniformLocation(pointProg, "uTransAm"),
    uFloatY: gl.getUniformLocation(pointProg, "uFloatY"),
    uPixelRatio: gl.getUniformLocation(pointProg, "uPixelRatio"),
    uViewScale: gl.getUniformLocation(pointProg, "uViewScale"),
    uFocusDim: gl.getUniformLocation(pointProg, "uFocusDim"),
  };

  const ambientLoc = {
    aPos: gl.getAttribLocation(ambientProg, "aPos"),
    aSeed: gl.getAttribLocation(ambientProg, "aSeed"),
    uMVP: gl.getUniformLocation(ambientProg, "uMVP"),
    uTime: gl.getUniformLocation(ambientProg, "uTime"),
    uTransAm: gl.getUniformLocation(ambientProg, "uTransAm"),
    uPixelRatio: gl.getUniformLocation(ambientProg, "uPixelRatio"),
  };

  // Ambient floating space GN particles (deterministic pseudo-random distribution)
  const AMBIENT_COUNT = 340;
  const ambientData = new Float32Array(AMBIENT_COUNT * 4);
  let prng = 230800;
  function rand() {
    prng = (prng * 1664525 + 1013904223) >>> 0;
    return prng / 4294967296;
  }
  for (let i = 0; i < AMBIENT_COUNT; i++) {
    const angle = rand() * Math.PI * 2;
    const radius = 0.72 + Math.pow(rand(), 0.7) * 2.15;
    ambientData[i * 4] = Math.cos(angle) * radius;
    ambientData[i * 4 + 1] = (rand() - 0.5) * 3.2;
    ambientData[i * 4 + 2] = Math.sin(angle) * radius - 0.3;
    ambientData[i * 4 + 3] = rand();
  }
  const ambientBuffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, ambientBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, ambientData, gl.STATIC_DRAW);

  // Model GPU buffers populated once `/assets/gn0000-holo.bin` loads
  let lineBuffer = null;
  let lineVertexCount = 0;
  let pointBuffer = null;
  let pointCount = 0;
  let modelReady = false;

  // ---------------------------------------------------------------------------
  // Dual-View Linked Camera & Motion State
  // ---------------------------------------------------------------------------
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const viewToggle = document.querySelector("#holo-view-toggle");
  const viewLabel = document.querySelector("#holo-view-label");

  // Two signature framing presets:
  //   "bust" — Giant 3/4 Upper-Body Close-Up (uploaded_media_0 heroic presence!)
  //   "full" — Wide Full-Body Levitating Orbit (uploaded_media_1 full silhouette!)
  const PRESETS = {
    bust: {
      dist: 1.86,
      targetX: -0.02,
      targetY: 0.34,
      targetZ: 0.0,
      baseYaw: 0.36,
      pitch: -0.04,
      fovDeg: 38,
      viewScale: 1.28,
      orbitSpeed: 0.0,
    },
    full: {
      dist: 2.74,
      targetX: 0.0,
      targetY: -0.01,
      targetZ: 0.0,
      baseYaw: -0.32,
      pitch: 0.04,
      fovDeg: 38,
      viewScale: 1.70,
      orbitSpeed: 0.19,
    },
  };

  let viewMode = "bust";      // "bust" | "full"
  let userPinnedView = false; // True once user manually picks a view via corner toggle
  let moving = true;
  let activeTransAm = false;
  let inferenceBusy = false;
  let transAmLevel = 0.0;
  let transAmOverride = null; // Optional manual override for preview/testing
  let focusDim = 1.0;

  // Smooth spring-damped camera state
  const cam = {
    dist: PRESETS.bust.dist,
    targetX: PRESETS.bust.targetX,
    targetY: PRESETS.bust.targetY,
    targetZ: PRESETS.bust.targetZ,
    yaw: PRESETS.bust.baseYaw,
    pitch: PRESETS.bust.pitch,
    viewScale: PRESETS.bust.viewScale,
    orbitAngle: 0.0,
    tabImpulse: 0.0,   // Smooth pull-out & swirl impulse when switching tabs
    stationYaw: 0.0,   // Subtle angle differentiation between GN-Drive & Veda
  };

  let pointerTargetX = 0;
  let pointerTargetY = 0;
  let pointerX = 0;
  let pointerY = 0;

  const projMat = new Float32Array(16);
  const viewMat = new Float32Array(16);
  const mvpMat = new Float32Array(16);

  let dpr = 1;
  let width = 1;
  let height = 1;
  let rafId = null;
  let lastNow = performance.now();
  let lastRenderNow = 0;
  let simTime = 1.6; // Start with scan wave already illuminating torso/head gracefully

  function updateViewToggleUI() {
    if (!viewToggle) return;
    const isFull = viewMode === "full";
    viewToggle.dataset.view = viewMode;
    viewToggle.setAttribute("aria-pressed", String(isFull));
    viewToggle.title = isFull ? "Switch hologram to 3/4 bust close-up" : "Switch hologram to full-body orbit";
    viewToggle.setAttribute("aria-label", viewToggle.title);
    if (viewLabel) viewLabel.textContent = isFull ? "FULL" : "BUST";
  }

  function setViewMode(nextMode, { pinned = false, impulse = 0.35 } = {}) {
    if (nextMode !== "bust" && nextMode !== "full") return;
    if (pinned) userPinnedView = true;
    if (viewMode !== nextMode) {
      viewMode = nextMode;
      cam.tabImpulse = Math.max(cam.tabImpulse, impulse);
      updateViewToggleUI();
      if (!moving) renderOnce();
    } else if (impulse > 0) {
      cam.tabImpulse = Math.max(cam.tabImpulse, impulse);
    }
  }

  function syncAppStates() {
    const vedaPanel = document.querySelector("#veda-panel");
    const translatorForm = document.querySelector("#translator");
    const vedaState = vedaPanel?.dataset.state || "";
    const vedaRefining = vedaPanel?.dataset.refining === "true";
    const translating = translatorForm?.dataset.translating === "true";

    const isRecording = vedaState === "recording";
    const isTranscribing = vedaState === "transcribing" || vedaState === "stopping";
    const isRefining = vedaState === "refining" || vedaRefining;

    activeTransAm = isRecording || isTranscribing || isRefining || translating;
    // Throttle framerate when local MLX ASR or Ollama LLM inference is actively running
    inferenceBusy = isTranscribing || isRefining || translating;

    const effectiveTransAm = transAmOverride !== null ? transAmOverride > 0.35 : activeTransAm;
    document.documentElement.dataset.transAm = effectiveTransAm ? "active" : "standby";
    if (!moving && modelReady) renderOnce();
  }

  function syncStationCamera(isSwitch = false) {
    const isVeda = location.hash === "#veda";
    cam.stationYaw = isVeda ? -0.34 : 0.0;
    if (isSwitch) {
      cam.tabImpulse = 0.85;
      if (!userPinnedView) {
        // Dual-view linkage: switching to an empty workstation gently reveals wider full-body pose,
        // while active content or default landing stays in iconic 3/4 heroic bust close-up!
        const activeHasContent = isVeda
          ? Boolean(document.querySelector("#voice-prompt")?.value.trim() || document.querySelector("#voice-transcript")?.value.trim())
          : Boolean(document.querySelector("#source")?.value.trim() || document.querySelector("#result")?.value.trim());
        viewMode = activeHasContent ? "bust" : (isVeda ? "full" : "bust");
        updateViewToggleUI();
      }
      if (!moving && modelReady) renderOnce();
    }
  }

  function resize() {
    dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    const rect = canvas.getBoundingClientRect();
    width = Math.max(1, Math.round(rect.width * dpr));
    height = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    gl.viewport(0, 0, width, height);
    if (!moving && modelReady) renderOnce();
  }

  // ---------------------------------------------------------------------------
  // Load Compact Binary GN-0000 Hologram Asset
  // ---------------------------------------------------------------------------
  async function loadModel() {
    try {
      const response = await fetch("/assets/gn0000-holo.bin");
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const buf = await response.arrayBuffer();
      const view = new DataView(buf);

      const magic =
        String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
      if (magic !== "GN00") throw new Error("Invalid hologram binary header");

      lineVertexCount = view.getUint32(8, true);
      pointCount = view.getUint32(12, true);
      const sx = view.getFloat32(16, true) / 32767.0;
      const sy = view.getFloat32(20, true) / 32767.0;
      const sz = view.getFloat32(24, true) / 32767.0;

      let offset = 32;

      // Unpack lines -> interleaved Float32Array [x, y, z, zone, weight]
      const lineFloats = new Float32Array(lineVertexCount * 5);
      for (let i = 0; i < lineVertexCount; i++) {
        const base = offset + i * 8;
        const o = i * 5;
        lineFloats[o] = view.getInt16(base, true) * sx;
        lineFloats[o + 1] = view.getInt16(base + 2, true) * sy;
        lineFloats[o + 2] = view.getInt16(base + 4, true) * sz;
        lineFloats[o + 3] = view.getUint8(base + 6);
        lineFloats[o + 4] = view.getUint8(base + 7) / 255.0;
      }
      offset += lineVertexCount * 8;

      // Unpack points -> interleaved Float32Array [x, y, z, nx, ny, nz, zone, weight, seed]
      const ptFloats = new Float32Array(pointCount * 9);
      for (let i = 0; i < pointCount; i++) {
        const base = offset + i * 12;
        const o = i * 9;
        ptFloats[o] = view.getInt16(base, true) * sx;
        ptFloats[o + 1] = view.getInt16(base + 2, true) * sy;
        ptFloats[o + 2] = view.getInt16(base + 4, true) * sz;
        ptFloats[o + 3] = view.getInt8(base + 6) / 127.0;
        ptFloats[o + 4] = view.getInt8(base + 7) / 127.0;
        ptFloats[o + 5] = view.getInt8(base + 8) / 127.0;
        ptFloats[o + 6] = view.getUint8(base + 9);
        ptFloats[o + 7] = view.getUint8(base + 10) / 255.0;
        ptFloats[o + 8] = view.getUint8(base + 11) / 255.0;
      }

      lineBuffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, lineBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, lineFloats, gl.STATIC_DRAW);

      pointBuffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, pointBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, ptFloats, gl.STATIC_DRAW);

      modelReady = true;
      resize();
      renderOnce();
      scheduleLoop();
    } catch (err) {
      console.warn("Could not load GN-0000 hologram asset:", err);
      canvas.hidden = true;
      document.documentElement.dataset.holo = "fallback";
    }
  }

  // ---------------------------------------------------------------------------
  // Render Pipeline (3 lightweight additive draw calls, depth-write off)
  // ---------------------------------------------------------------------------
  function stepSimulation(dt) {
    const preset = PRESETS[viewMode];
    const smooth = 1.0 - Math.exp(-dt * 3.6);
    const fastSmooth = 1.0 - Math.exp(-dt * 6.0);

    // Smoothly decay workstation-switch sweep impulse
    cam.tabImpulse *= Math.exp(-dt * 2.1);

    // Target Trans-AM intensity (0 = standby hollow pink, 1 = energized Trans-AM surge)
    const targetTrans = transAmOverride !== null ? transAmOverride : (activeTransAm ? 1.0 : 0.0);
    transAmLevel += (targetTrans - transAmLevel) * fastSmooth;

    // Gentle focus dim while typing so text remains effortlessly legible
    const activeEl = document.activeElement;
    const isTyping = activeEl && activeEl.tagName === "TEXTAREA";
    const targetFocusDim = isTyping ? 0.84 : 1.0;
    focusDim += (targetFocusDim - focusDim) * smooth;

    // Mouse parallax smoothing
    const pTargetX = reducedMotion.matches ? 0 : pointerTargetX;
    const pTargetY = reducedMotion.matches ? 0 : pointerTargetY;
    pointerX += (pTargetX - pointerX) * fastSmooth;
    pointerY += (pTargetY - pointerY) * fastSmooth;

    if (viewMode === "full") {
      cam.orbitAngle += dt * preset.orbitSpeed;
    } else {
      // Gently unwind orbit angle toward 0 when returning to bust close-up
      const wrapped = Math.atan2(Math.sin(cam.orbitAngle), Math.cos(cam.orbitAngle));
      cam.orbitAngle = wrapped * Math.exp(-dt * 2.8);
    }

    const swayYaw = viewMode === "bust"
      ? Math.sin(simTime * 0.34) * 0.11 + cam.stationYaw + cam.tabImpulse * 0.38
      : cam.orbitAngle + cam.stationYaw * 0.35;

    const targetDist = preset.dist + cam.tabImpulse * (viewMode === "bust" ? 0.58 : 0.25);
    const targetYaw = preset.baseYaw + swayYaw + pointerX * 0.15;
    const targetPitch = preset.pitch - pointerY * 0.075 + Math.sin(simTime * 0.45) * 0.018;

    cam.dist += (targetDist - cam.dist) * smooth;
    cam.targetX += (preset.targetX - cam.targetX) * smooth;
    cam.targetY += (preset.targetY - cam.targetY) * smooth;
    cam.targetZ += (preset.targetZ - cam.targetZ) * smooth;
    cam.yaw += (targetYaw - cam.yaw) * smooth;
    cam.pitch += (targetPitch - cam.pitch) * smooth;
    cam.viewScale += (preset.viewScale - cam.viewScale) * smooth;
  }

  function drawFrame() {
    if (!modelReady) return;

    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);

    const aspect = width / height;
    const preset = PRESETS[viewMode];
    // Slightly widen FOV on narrow/mobile screens so Twin GN Drives never clip
    const responsiveFov = aspect < 1.15 ? preset.fovDeg + (1.15 - aspect) * 18 : preset.fovDeg;
    mat4Perspective(projMat, (responsiveFov * Math.PI) / 180, aspect, 0.1, 20.0);

    const cosP = Math.cos(cam.pitch);
    const eye = [
      cam.targetX + Math.sin(cam.yaw) * cosP * cam.dist,
      cam.targetY + Math.sin(cam.pitch) * cam.dist,
      cam.targetZ + Math.cos(cam.yaw) * cosP * cam.dist,
    ];
    const target = [cam.targetX, cam.targetY, cam.targetZ];
    mat4LookAt(viewMat, eye, target, [0, 1, 0]);
    mat4Multiply(mvpMat, projMat, viewMat);

    // Periodic holographic scanner wave sweeping gracefully from feet to V-fin
    const scanSpeed = 0.22 + transAmLevel * 0.14;
    const scanPhase = (simTime * scanSpeed) % 1.0;
    const scanY = -1.25 + scanPhase * 2.55;
    const floatY = Math.sin(simTime * 0.92) * 0.018;

    // 1. Ambient orbital GN particle field
    gl.useProgram(ambientProg);
    gl.bindBuffer(gl.ARRAY_BUFFER, ambientBuffer);
    gl.enableVertexAttribArray(ambientLoc.aPos);
    gl.vertexAttribPointer(ambientLoc.aPos, 3, gl.FLOAT, false, 16, 0);
    gl.enableVertexAttribArray(ambientLoc.aSeed);
    gl.vertexAttribPointer(ambientLoc.aSeed, 1, gl.FLOAT, false, 16, 12);
    gl.uniformMatrix4fv(ambientLoc.uMVP, false, mvpMat);
    gl.uniform1f(ambientLoc.uTime, simTime);
    gl.uniform1f(ambientLoc.uTransAm, transAmLevel);
    gl.uniform1f(ambientLoc.uPixelRatio, dpr);
    gl.drawArrays(gl.POINTS, 0, AMBIENT_COUNT);

    // 2. GN-0000 Hollow Hologram Scan Wireframe (gl.LINES)
    gl.useProgram(lineProg);
    gl.bindBuffer(gl.ARRAY_BUFFER, lineBuffer);
    gl.enableVertexAttribArray(lineLoc.aPos);
    gl.vertexAttribPointer(lineLoc.aPos, 3, gl.FLOAT, false, 20, 0);
    gl.enableVertexAttribArray(lineLoc.aZone);
    gl.vertexAttribPointer(lineLoc.aZone, 1, gl.FLOAT, false, 20, 12);
    gl.enableVertexAttribArray(lineLoc.aWeight);
    gl.vertexAttribPointer(lineLoc.aWeight, 1, gl.FLOAT, false, 20, 16);
    gl.uniformMatrix4fv(lineLoc.uMVP, false, mvpMat);
    gl.uniform1f(lineLoc.uTime, simTime);
    gl.uniform1f(lineLoc.uScanY, scanY);
    gl.uniform1f(lineLoc.uTransAm, transAmLevel);
    gl.uniform1f(lineLoc.uFloatY, floatY);
    gl.uniform1f(lineLoc.uFocusDim, focusDim);
    gl.drawArrays(gl.LINES, 0, lineVertexCount);

    // 3. GN-0000 Dynamic 3D Particle Silhouette & Twin Drive Streams (gl.POINTS)
    gl.useProgram(pointProg);
    gl.bindBuffer(gl.ARRAY_BUFFER, pointBuffer);
    gl.enableVertexAttribArray(pointLoc.aPos);
    gl.vertexAttribPointer(pointLoc.aPos, 3, gl.FLOAT, false, 36, 0);
    gl.enableVertexAttribArray(pointLoc.aNormal);
    gl.vertexAttribPointer(pointLoc.aNormal, 3, gl.FLOAT, false, 36, 12);
    gl.enableVertexAttribArray(pointLoc.aZone);
    gl.vertexAttribPointer(pointLoc.aZone, 1, gl.FLOAT, false, 36, 24);
    gl.enableVertexAttribArray(pointLoc.aWeight);
    gl.vertexAttribPointer(pointLoc.aWeight, 1, gl.FLOAT, false, 36, 28);
    gl.enableVertexAttribArray(pointLoc.aSeed);
    gl.vertexAttribPointer(pointLoc.aSeed, 1, gl.FLOAT, false, 36, 32);
    gl.uniformMatrix4fv(pointLoc.uMVP, false, mvpMat);
    gl.uniform3f(pointLoc.uCamPos, eye[0], eye[1], eye[2]);
    gl.uniform1f(pointLoc.uTime, simTime);
    gl.uniform1f(pointLoc.uScanY, scanY);
    gl.uniform1f(pointLoc.uTransAm, transAmLevel);
    gl.uniform1f(pointLoc.uFloatY, floatY);
    gl.uniform1f(pointLoc.uPixelRatio, dpr);
    gl.uniform1f(pointLoc.uViewScale, cam.viewScale);
    gl.uniform1f(pointLoc.uFocusDim, focusDim);
    gl.drawArrays(gl.POINTS, 0, pointCount);
  }

  function renderOnce() {
    stepSimulation(0.016);
    drawFrame();
  }

  function tick(now) {
    rafId = null;
    if (!moving || document.hidden || !modelReady) return;

    // Performance protection: throttle to ~26 fps during active local MLX ASR / Ollama inference
    const minFrameMs = inferenceBusy ? 38 : 0;
    if (minFrameMs > 0 && now - lastRenderNow < minFrameMs) {
      rafId = requestAnimationFrame(tick);
      return;
    }

    const dt = Math.min(0.05, Math.max(0.001, (now - lastNow) / 1000));
    lastNow = now;
    lastRenderNow = now;
    simTime += dt;

    stepSimulation(dt);
    drawFrame();
    rafId = requestAnimationFrame(tick);
  }

  function scheduleLoop() {
    if (!modelReady) return;
    if (!moving || document.hidden) {
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      return;
    }
    if (rafId === null) {
      lastNow = performance.now();
      rafId = requestAnimationFrame(tick);
    }
  }

  // ---------------------------------------------------------------------------
  // Event Bindings & Observers
  // ---------------------------------------------------------------------------
  window.addEventListener("resize", resize);
  window.addEventListener("hashchange", () => syncStationCamera(true));
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) scheduleLoop();
    else scheduleLoop();
  });

  window.addEventListener("pointermove", (event) => {
    if (reducedMotion.matches) return;
    pointerTargetX = (event.clientX / Math.max(1, window.innerWidth) - 0.5) * 2.0;
    pointerTargetY = (event.clientY / Math.max(1, window.innerHeight) - 0.5) * 2.0;
  }, { passive: true });

  window.addEventListener("pointerleave", () => {
    pointerTargetX = 0;
    pointerTargetY = 0;
  }, { passive: true });

  if (viewToggle) {
    viewToggle.addEventListener("click", () => {
      setViewMode(viewMode === "bust" ? "full" : "bust", { pinned: true, impulse: 0.45 });
    });
  }

  // Sync with existing Play/Pause motion preference from orbit.js
  document.addEventListener("orbit-motion-change", (event) => {
    moving = Boolean(event.detail?.moving);
    if (!moving) renderOnce();
    scheduleLoop();
  });

  // Sync with Veda & Translation active inference states
  document.addEventListener("veda-state", syncAppStates);
  const translatorForm = document.querySelector("#translator");
  const vedaPanel = document.querySelector("#veda-panel");
  const observer = new MutationObserver(syncAppStates);
  if (translatorForm) observer.observe(translatorForm, { attributes: true, attributeFilter: ["data-translating"] });
  if (vedaPanel) observer.observe(vedaPanel, { attributes: true, attributeFilter: ["data-state", "data-refining"] });

  // Focus/blur dimming coordination
  document.addEventListener("focusin", () => { if (!moving && modelReady) renderOnce(); });
  document.addEventListener("focusout", () => { if (!moving && modelReady) renderOnce(); });

  // Cleanly handle WebGL context loss
  canvas.addEventListener("webglcontextlost", (event) => {
    event.preventDefault();
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  });

  // Initial state sync
  let initialPref = null;
  try { initialPref = localStorage.getItem("orbit-motion"); } catch { /* Optional */ }
  moving = initialPref ? initialPref === "on" : !reducedMotion.matches;
  updateViewToggleUI();
  syncStationCamera(false);
  syncAppStates();
  loadModel();

  // Lightweight inspection hook for camera/state verification
  window.__holo00 = {
    setView(mode, immediate = false) {
      setViewMode(mode, { pinned: true, impulse: immediate ? 0 : 0.4 });
      if (immediate && modelReady) {
        const p = PRESETS[viewMode];
        cam.dist = p.dist;
        cam.targetX = p.targetX;
        cam.targetY = p.targetY;
        cam.targetZ = p.targetZ;
        cam.yaw = p.baseYaw;
        cam.pitch = p.pitch;
        cam.viewScale = p.viewScale;
        cam.orbitAngle = 0;
        cam.tabImpulse = 0;
        cam.stationYaw = 0;
        drawFrame();
      }
    },
    setTransAm(level) {
      transAmOverride = level === null ? null : Math.max(0, Math.min(1, Number(level)));
      if (transAmOverride !== null) transAmLevel = transAmOverride;
      syncAppStates();
      if (modelReady) drawFrame();
    },
    getState() {
      return {
        ready: modelReady,
        viewMode,
        lineVertices: lineVertexCount,
        points: pointCount,
        transAmLevel,
        inferenceBusy,
        moving,
      };
    },
  };
})();
