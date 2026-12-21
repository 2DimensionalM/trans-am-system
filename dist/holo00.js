(() => {
  const canvas = document.querySelector("#holo-canvas");
  if (!canvas) return;

  const gl =
    canvas.getContext("webgl2", { alpha: false, antialias: true, depth: true, powerPreference: "high-performance" }) ||
    canvas.getContext("webgl", { alpha: false, antialias: true, depth: true, powerPreference: "high-performance" });

  if (!gl) {
    canvas.hidden = true;
    document.documentElement.dataset.holo = "fallback";
    return;
  }

  const isWebGL2 = typeof WebGL2RenderingContext !== "undefined" && gl instanceof WebGL2RenderingContext;
  document.documentElement.dataset.holo = isWebGL2 ? "webgl2" : "webgl";

  // ---------------------------------------------------------------------------
  // Utility: Shader Compilation & Program Linking
  // ---------------------------------------------------------------------------
  function compileShader(type, src) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, src);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(shader);
      gl.deleteShader(shader);
      throw new Error(`Shader compile error: ${log}`);
    }
    return shader;
  }

  function createProgram(vsSrc, fsSrc) {
    const vs = compileShader(gl.VERTEX_SHADER, vsSrc);
    const fs = compileShader(gl.FRAGMENT_SHADER, fsSrc);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(prog);
      gl.deleteProgram(prog);
      throw new Error(`Program link error: ${log}`);
    }
    return prog;
  }

  // ---------------------------------------------------------------------------
  // Matrix Math (Minimal Column-Major Float32 Mat4)
  // ---------------------------------------------------------------------------
  function mat4Perspective(out, fovy, aspect, near, far) {
    const f = 1.0 / Math.tan(fovy * 0.5);
    const nf = 1.0 / (near - far);
    out.fill(0);
    out[0] = f / aspect;
    out[5] = f;
    out[10] = (far + near) * nf;
    out[11] = -1;
    out[14] = 2 * far * near * nf;
    return out;
  }

  function mat4LookAt(out, eye, center, up) {
    let zx = eye[0] - center[0];
    let zy = eye[1] - center[1];
    let zz = eye[2] - center[2];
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
      out[col * 4]     = a[0] * b0 + a[4] * b1 + a[8]  * b2 + a[12] * b3;
      out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9]  * b2 + a[13] * b3;
      out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
      out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
    }
    return out;
  }

  // ---------------------------------------------------------------------------
  // 1. Astrophotography Deep-Space Milky Way Backdrop Shader
  // ---------------------------------------------------------------------------
  const QUAD_VS = `
    precision highp float;
    attribute vec2 aPos;
    varying vec2 vUv;
    void main() {
      vUv = aPos * 0.5 + 0.5;
      gl_Position = vec4(aPos, 0.0, 1.0);
    }
  `;

  const COSMOS_FS = `
    precision highp float;
    uniform sampler2D uCosmosTex;
    uniform float uHasCosmos;
    uniform vec2 uResolution;
    uniform vec2 uTexSize;
    uniform vec2 uParallax;
    uniform float uTime;
    uniform float uTransAm;
    uniform float uZoom;

    varying vec2 vUv;

    void main() {
      vec2 screenAspect = vec2(uResolution.x / max(uResolution.y, 1.0), 1.0);
      vec2 texAspect = vec2(uTexSize.x / max(uTexSize.y, 1.0), 1.0);

      vec2 centered = vUv - 0.5;
      float scale = max(screenAspect.x / texAspect.x, 1.0);
      vec2 coverUv = centered * vec2(screenAspect.x / (texAspect.x * scale), 1.0 / scale);

      float zoomFactor = 0.90 - uZoom * 0.04;
      vec2 drift = vec2(sin(uTime * 0.018) * 0.012, cos(uTime * 0.014) * 0.008);
      vec2 uv = coverUv * zoomFactor + 0.5 + drift - uParallax * 0.018;
      uv = clamp(uv, 0.002, 0.998);

      vec3 col = vec3(0.014, 0.010, 0.028);
      if (uHasCosmos > 0.5) {
        vec3 astro = texture2D(uCosmosTex, vec2(uv.x, 1.0 - uv.y)).rgb;
        astro = pow(max(astro, vec3(0.0)), vec3(1.06));
        col = astro * 0.88;
      }

      float r2 = dot(centered * vec2(1.15, 1.0), centered * vec2(1.15, 1.0));
      vec3 roseAura = vec3(0.24, 0.04, 0.14) * exp(-r2 * 4.2) * (0.28 + 0.55 * uTransAm);
      col += roseAura;

      float vig = smoothstep(1.18, 0.24, length(centered * vec2(1.08, 1.0)));
      col *= (0.62 + 0.38 * vig);

      gl_FragColor = vec4(col, 1.0);
    }
  `;

  // ---------------------------------------------------------------------------
  // 2. Real-Time Twinkling 3D Depth Starfield Shader (3,800 Stars)
  // ---------------------------------------------------------------------------
  const STAR_VS = `
    precision highp float;
    attribute vec3 aPos;
    attribute vec3 aColor;
    attribute vec3 aParams;

    uniform vec2 uParallax;
    uniform float uTime;
    uniform float uPixelRatio;
    uniform float uAspect;
    uniform float uZoom;

    varying vec3 vColor;
    varying float vBright;
    varying float vSpike;

    void main() {
      float depth = aPos.z;
      vec2 p = aPos.xy;
      float rot = uTime * 0.0045 * (0.35 + 0.65 * depth);
      float c = cos(rot);
      float s = sin(rot);
      p = mat2(c, -s, s, c) * p;
      p += uParallax * (0.045 * depth);
      p *= (1.0 + uZoom * 0.06 * depth);

      gl_Position = vec4(p.x / max(uAspect * 0.62, 0.72), p.y, 0.0, 1.0);

      float twinkle = 0.72 + 0.28 * sin(uTime * (1.2 + aParams.y * 2.4) + aParams.y * 41.3);
      float glint = pow(max(0.0, sin(uTime * 0.7 + aParams.y * 19.7)), 14.0);
      vBright = aParams.z * twinkle + glint * 0.35 * aParams.z;
      vColor = aColor;
      vSpike = step(0.86, aParams.z);

      float sz = aParams.x * (0.85 + 0.25 * twinkle) * uPixelRatio;
      gl_PointSize = clamp(sz, 1.0, 11.0 * uPixelRatio);
    }
  `;

  const STAR_FS = `
    precision highp float;
    varying vec3 vColor;
    varying float vBright;
    varying float vSpike;

    void main() {
      vec2 uv = gl_PointCoord - vec2(0.5);
      float d2 = dot(uv, uv);
      if (d2 > 0.25) discard;

      float core = exp(-d2 * 96.0);
      float halo = exp(-d2 * 22.0) * 0.38;

      float spike = 0.0;
      if (vSpike > 0.5) {
        float sx = exp(-abs(uv.y) * 44.0) * exp(-abs(uv.x) * 6.5);
        float sy = exp(-abs(uv.x) * 44.0) * exp(-abs(uv.y) * 6.5);
        spike = (sx + sy) * 0.36;
      }

      float intensity = (core + halo + spike) * vBright;
      vec3 col = mix(vColor, vec3(1.0), clamp(core * 0.65, 0.0, 0.85));
      gl_FragColor = vec4(col * intensity, intensity);
    }
  `;

  // ---------------------------------------------------------------------------
  // 3. True Rigid-Body 3D GN-0000 Mesh Shaders (Depth Pre-Pass + Fresnel Shell)
  //    Zero 2D texture stretching — 100% real PerspectiveCamera 3D geometry!
  // ---------------------------------------------------------------------------
  const MESH_DEPTH_VS = `
    precision highp float;
    attribute vec3 aPos;
    uniform mat4 uMVP;
    uniform float uFloatY;
    void main() {
      vec3 p = aPos;
      p.y += uFloatY;
      gl_Position = uMVP * vec4(p, 1.0);
    }
  `;

  const MESH_DEPTH_FS = `
    precision highp float;
    void main() {
      gl_FragColor = vec4(0.0);
    }
  `;

  const MESH_HOLO_VS = `
    precision highp float;
    attribute vec3 aPos;
    attribute vec3 aNormal;
    attribute float aZone;
    attribute float aCurv;

    uniform mat4 uMVP;
    uniform float uFloatY;

    varying vec3 vLocalPos;
    varying vec3 vWorldPos;
    varying vec3 vNormal;
    varying float vZone;
    varying float vCurv;

    void main() {
      vec3 p = aPos;
      vLocalPos = aPos;
      p.y += uFloatY;
      vWorldPos = p;
      vNormal = aNormal;
      vZone = aZone;
      vCurv = aCurv;
      gl_Position = uMVP * vec4(p, 1.0);
    }
  `;

  const MESH_HOLO_FS = `
    precision highp float;
    uniform vec3 uCameraPos;
    uniform float uTime;
    uniform float uScanY;
    uniform float uTransAm;
    uniform float uFocusDim;
    uniform float uLayerAlpha;

    varying vec3 vLocalPos;
    varying vec3 vWorldPos;
    varying vec3 vNormal;
    varying float vZone;
    varying float vCurv;

    void main() {
      vec3 N = normalize(vNormal);
      vec3 V = normalize(uCameraPos - vWorldPos);
      float ndotv = abs(dot(N, V));

      // Hollow crystal-clear Fresnel armor shell: razor-sharp rims + translucent dark interiors
      float fresnel = pow(clamp(1.0 - ndotv, 0.0, 1.0), 2.35);
      float rimTight = pow(clamp(1.0 - ndotv, 0.0, 1.0), 4.6);

      // Subtle directional 3D studio rim sculpting (zero muddy fog fill)
      vec3 keyDir = normalize(vec3(0.45, 0.62, 0.65));
      vec3 rimDir = normalize(vec3(-0.72, 0.28, -0.35));
      float keyDiff = max(0.0, dot(N, keyDir));
      float rimDiff = max(0.0, dot(N, rimDir));

      // World-space 3D holographic micro-scanlines + volumetric Y-axis laser scan wave
      float scanLine = 0.84 + 0.16 * sin(vWorldPos.y * 205.0 - uTime * 4.8);
      float dScan = vWorldPos.y - uScanY;
      float scanLead = exp(-pow(dScan * 14.5, 2.0));
      float scanTrail = smoothstep(-0.34, 0.0, dScan) * smoothstep(0.04, -0.01, dScan) * 0.42;
      float scan = clamp(scanLead + scanTrail, 0.0, 1.35);

      // Haute Trans-AM Pink / Crimson Rose / Sakura-White palette
      vec3 deepCrimson = vec3(0.56, 0.05, 0.28);
      vec3 transPink   = vec3(0.98, 0.28, 0.66);
      vec3 sakuraGlow  = vec3(1.00, 0.74, 0.90);
      vec3 whiteHot    = vec3(1.00, 0.96, 0.99);

      float ridge = pow(clamp(vCurv, 0.0, 1.0), 1.15);
      float shell = 0.022 + keyDiff * 0.085 + rimDiff * 0.055 + fresnel * 0.74 + ridge * 0.46;

      vec3 col = mix(deepCrimson, transPink, clamp(fresnel * 0.85 + ridge * 0.58 + keyDiff * 0.20, 0.0, 1.0));
      col = mix(col, sakuraGlow, clamp(rimTight * 0.82 + ridge * 0.42, 0.0, 0.90));

      // Analytic 3D world-space precision glowing cores (ZERO blocky vertex interpolation patches!)
      // 1) Circular Chest GN Condenser core at (0.0, 0.555, z > 0.21)
      float chestR = length(vLocalPos.xy - vec2(0.0, 0.555));
      float chestMask = smoothstep(0.20, 0.23, vLocalPos.z);
      float chestCore = exp(-pow(chestR / 0.028, 2.0)) * chestMask;
      float chestRing = exp(-pow((chestR - 0.036) / 0.006, 2.0)) * chestMask * 0.75;

      // 2) Sleek angled Gundam Twin Eyes inside the visor cavity
      float ex = abs(vLocalPos.x);
      float eyeSlantY = 0.790 + (ex - 0.018) * 0.30;
      float eyeMask = smoothstep(0.11, 0.135, vLocalPos.z)
        * smoothstep(0.014, 0.020, ex) * smoothstep(0.054, 0.044, ex)
        * exp(-pow((vLocalPos.y - eyeSlantY) / 0.0052, 2.0));

      // 3) Compact Forehead Main Camera Crystal
      float fhDist = abs(vLocalPos.x) * 1.45 + abs(vLocalPos.y - 0.855);
      float fhMask = smoothstep(0.125, 0.142, vLocalPos.z) * smoothstep(0.016, 0.004, fhDist);

      float hotOptics = clamp(chestCore * 1.15 + chestRing + eyeMask * 1.35 + fhMask * 0.95, 0.0, 1.5);

      // Subtle zone boost for Twin GN Drives (4) & crisp Head/Fists (2)
      if (vZone > 3.5) {
        float pulse = 0.80 + 0.20 * sin(uTime * 3.8 + abs(vLocalPos.x) * 8.0);
        col = mix(col, sakuraGlow, 0.26 + uTransAm * 0.25);
        shell *= (1.16 + uTransAm * 0.32) * pulse;
      } else if (vZone > 1.5 && vZone < 2.5) {
        shell *= 1.12;
        col = mix(col, sakuraGlow, clamp(ridge * 0.42 + fresnel * 0.18, 0.0, 0.62));
      }

      // Blend sleek white-pink optical cores smoothly into the 3D hologram
      col = mix(col, whiteHot, clamp(hotOptics * 0.82, 0.0, 0.96));
      shell += hotOptics * (0.68 + uTransAm * 0.25);

      // Laser scanner wave illuminates real 3D geometry cleanly as it passes
      col = mix(col, whiteHot, clamp(scan * 0.56, 0.0, 0.82));
      float energy = shell * (1.0 + scan * 0.72) * scanLine * (0.82 + uTransAm * 0.28) * uFocusDim * uLayerAlpha;

      gl_FragColor = vec4(col * energy, 1.0);
    }
  `;

  // ---------------------------------------------------------------------------
  // 4. Crisp 3D Mechanical Crease & Welded CAD Reticle Lines (gl.LINES)
  // ---------------------------------------------------------------------------
  const LINE_VS = `
    precision highp float;
    attribute vec3 aPos;
    attribute float aZone;
    attribute float aWeight;

    uniform mat4 uMVP;
    uniform float uScanY;
    uniform float uFloatY;
    uniform float uDepthBias;

    varying float vZone;
    varying float vWeight;
    varying float vScan;

    void main() {
      vec3 p = aPos;
      p.y += uFloatY;
      vec4 clip = uMVP * vec4(p, 1.0);
      // Tiny clip-space depth pull prevents Z-fighting on front-facing armor creases
      clip.z -= uDepthBias * clip.w;
      gl_Position = clip;

      vZone = aZone;
      vWeight = aWeight;
      float dScan = p.y - uScanY;
      vScan = clamp(exp(-pow(dScan * 14.0, 2.0)) + smoothstep(-0.30, 0.0, dScan) * smoothstep(0.05, -0.01, dScan) * 0.40, 0.0, 1.35);
    }
  `;

  const LINE_FS = `
    precision highp float;
    uniform float uTransAm;
    uniform float uFocusDim;
    uniform float uLayerAlpha;

    varying float vZone;
    varying float vWeight;
    varying float vScan;

    void main() {
      vec3 rose = vec3(1.00, 0.36, 0.72);
      vec3 sakura = vec3(1.00, 0.78, 0.92);
      vec3 hot = vec3(1.00, 0.96, 0.99);

      vec3 col = mix(rose, sakura, clamp(0.32 + vScan * 0.45, 0.0, 0.88));
      float baseAlpha = 0.26;

      if (vZone > 3.5) {
        // Twin GN Drive coaxial rings & meridians
        col = mix(sakura, hot, 0.42 + uTransAm * 0.25);
        baseAlpha = 0.46;
      } else if (vZone > 2.5) {
        // Glowing Twin Eyes, Forehead Crystal & Chest GN Condenser reticle
        col = mix(sakura, hot, 0.78);
        baseAlpha = 0.88;
      } else if (vZone > 1.5) {
        // Head, Dual V-fins & Clenched Fists mechanical linework
        col = mix(rose, sakura, 0.58);
        baseAlpha = 0.38;
      }

      col = mix(col, hot, clamp(vScan * 0.62, 0.0, 0.88));
      float alpha = vWeight * (baseAlpha + vScan * 0.36) * (0.90 + uTransAm * 0.32) * uFocusDim * uLayerAlpha;
      gl_FragColor = vec4(col * alpha, alpha);
    }
  `;

  // ---------------------------------------------------------------------------
  // 5. 48,000 Hi-Res Rigid 3D Surface Particles & Twin GN Drive Streams
  // ---------------------------------------------------------------------------
  const POINT_VS = `
    precision highp float;
    attribute vec3 aPos;
    attribute vec3 aNormal;
    attribute float aZone;
    attribute float aWeight;
    attribute float aSeed;

    uniform mat4 uMVP;
    uniform vec3 uCameraPos;
    uniform float uTime;
    uniform float uScanY;
    uniform float uTransAm;
    uniform float uFloatY;
    uniform float uPixelRatio;
    uniform float uViewScale;

    varying float vZone;
    varying float vScan;
    varying float vAlpha;
    varying float vStream;
    varying float vFresnel;

    void main() {
      vec3 p = aPos;
      vec3 n = normalize(aNormal + vec3(0.0001));
      float phase = aSeed * 6.2831853;

      // Rigid surface lock: ZERO blurring jitter on Head/Face/V-fins/Fists (Zone 2 & 3)!
      float rigidMask = step(1.5, aZone) * (1.0 - step(3.5, aZone));
      float shimmerAmp = mix(0.0014, 0.00025, rigidMask);
      p += n * (0.0028 + sin(uTime * 1.8 + phase) * shimmerAmp);

      // Twin GN Drives (Zone 4): ~46% of particles stream gracefully outward along real 3D cone axes!
      float streamFade = 1.0;
      float isStream = step(0.54, aSeed) * step(3.5, aZone);
      if (isStream > 0.5) {
        float life = fract(uTime * (0.30 + uTransAm * 0.24) + aSeed * 4.37);
        float ease = life * (1.28 - 0.28 * life);
        float side = aPos.x >= 0.0 ? 1.0 : -1.0;
        vec3 emitDir = normalize(vec3(
          side * (0.86 + 0.24 * sin(phase)),
          0.32 + 0.22 * cos(phase * 1.4),
          0.06 + 0.28 * sin(phase * 2.1)
        ));
        vec3 curl = vec3(
          sin(life * 6.4 + phase) * 0.04,
          life * 0.14,
          cos(life * 5.6 + phase) * 0.04
        );
        p += emitDir * (ease * (0.46 + uTransAm * 0.24)) + curl * ease;
        streamFade = smoothstep(0.0, 0.10, life) * (1.0 - smoothstep(0.42, 1.0, life));
      }

      // Gentle detached outer GN mist (~6% of armor contour particles only — never from face/fists)
      float isMist = step(0.94, aSeed) * (1.0 - step(1.5, aZone));
      if (isMist > 0.5) {
        float life = fract(uTime * (0.18 + uTransAm * 0.14) + aSeed * 7.13);
        p += n * (0.04 * life) + vec3(sin(life * 4.8 + phase) * 0.025, life * 0.14, cos(life * 4.0 + phase) * 0.03);
        streamFade = smoothstep(0.0, 0.16, life) * (1.0 - smoothstep(0.46, 1.0, life));
      }

      p.y += uFloatY;
      vec4 clip = uMVP * vec4(p, 1.0);
      // Pull surface particles infinitesimally forward so front particles pass hardware Z-test cleanly
      clip.z -= 0.0024 * clip.w;
      gl_Position = clip;

      vec3 V = normalize(uCameraPos - p);
      vFresnel = pow(clamp(1.0 - abs(dot(n, V)), 0.0, 1.0), 1.45);

      float dScan = p.y - uScanY;
      float scan = clamp(exp(-pow(dScan * 13.5, 2.0)) + smoothstep(-0.32, 0.0, dScan) * smoothstep(0.05, -0.01, dScan) * 0.42, 0.0, 1.3);
      float twinkle = 0.68 + 0.32 * sin(uTime * 2.8 + phase * 3.7);

      float baseSize = 1.25;
      if (aZone > 3.5) baseSize = 1.95;
      else if (aZone > 2.5) baseSize = 1.85;
      else if (aZone > 1.5) baseSize = 1.35;

      float persp = (baseSize * (0.72 + aWeight * 0.42) + scan * 1.25 + isStream * 1.75) * uViewScale * uPixelRatio / max(clip.w, 0.5);
      gl_PointSize = clamp(persp, 1.0, 6.8 * uPixelRatio);

      vZone = aZone;
      vScan = scan;
      vStream = max(isStream, isMist);
      vAlpha = aWeight * twinkle * streamFade;
    }
  `;

  const POINT_FS = `
    precision highp float;
    uniform float uTransAm;
    uniform float uFocusDim;

    varying float vZone;
    varying float vScan;
    varying float vAlpha;
    varying float vStream;
    varying float vFresnel;

    void main() {
      vec2 uv = gl_PointCoord - vec2(0.5);
      float d2 = dot(uv, uv);
      if (d2 > 0.25) discard;

      float halo = exp(-d2 * 20.0);
      float core = exp(-d2 * 74.0);
      float shape = halo * 0.55 + core * 0.85;

      vec3 deepPink  = vec3(0.95, 0.18, 0.56);
      vec3 transPink = vec3(1.00, 0.42, 0.75);
      vec3 sakura    = vec3(1.00, 0.78, 0.91);
      vec3 whiteHot  = vec3(1.00, 0.96, 0.99);

      vec3 col = mix(deepPink, transPink, 0.55 + vFresnel * 0.35);
      float boost = 0.14 + vFresnel * 0.16;
      if (vZone > 3.5) {
        col = mix(transPink, sakura, 0.58);
        boost = 0.44;
      } else if (vZone > 2.5) {
        col = mix(sakura, whiteHot, 0.62);
        boost = 0.36;
      } else if (vZone > 1.5) {
        col = mix(transPink, sakura, 0.45);
        boost = 0.22 + vFresnel * 0.14;
      }

      col = mix(col, whiteHot, clamp(core * 0.38 + vScan * 0.58 + vStream * 0.28, 0.0, 0.88));
      float alpha = shape * vAlpha * boost * (0.65 + vScan * 0.95 + vStream * 0.90) * (0.88 + uTransAm * 0.42) * uFocusDim;
      alpha = clamp(alpha, 0.0, 0.88);
      gl_FragColor = vec4(col * alpha, alpha);
    }
  `;

  // ---------------------------------------------------------------------------
  // 6. Floating Foreground Trans-AM GN Light Dust Shader (Bokeh Photons)
  // ---------------------------------------------------------------------------
  const DUST_VS = `
    precision highp float;
    attribute vec3 aPos;
    attribute float aSeed;

    uniform mat4 uMVP;
    uniform float uTime;
    uniform float uTransAm;
    uniform float uPixelRatio;

    varying float vAlpha;
    varying float vSeed;

    void main() {
      vec3 p = aPos;
      float phase = aSeed * 6.2831853;
      float speed = 0.065 + uTransAm * 0.055;
      p.y = mod(p.y + uTime * speed + 1.8, 3.6) - 1.8;
      p.x += sin(uTime * 0.34 + phase + p.y * 1.4) * 0.085;
      p.z += cos(uTime * 0.29 + phase * 1.2 + p.x * 1.2) * 0.075;

      vec4 clip = uMVP * vec4(p, 1.0);
      gl_Position = clip;

      float fadeY = smoothstep(-1.75, -1.05, p.y) * smoothstep(1.75, 1.05, p.y);
      float pulse = 0.52 + 0.48 * sin(uTime * 1.8 + phase * 2.7);
      vAlpha = fadeY * pulse * (0.24 + uTransAm * 0.34);
      vSeed = aSeed;

      float sz = (2.8 + aSeed * 5.2) * uPixelRatio / max(clip.w * 0.55, 0.65);
      gl_PointSize = clamp(sz, 1.5, 12.0 * uPixelRatio);
    }
  `;

  const DUST_FS = `
    precision highp float;
    varying float vAlpha;
    varying float vSeed;

    void main() {
      vec2 uv = gl_PointCoord - vec2(0.5);
      float d2 = dot(uv, uv);
      if (d2 > 0.25) discard;
      float soft = exp(-d2 * 14.0);
      float core = exp(-d2 * 48.0);
      vec3 col = mix(vec3(1.0, 0.36, 0.72), vec3(1.0, 0.84, 0.94), vSeed * 0.6 + core * 0.4);
      float a = (soft * 0.65 + core * 0.45) * vAlpha;
      gl_FragColor = vec4(col * a, a);
    }
  `;

  // ---------------------------------------------------------------------------
  // 7. Multi-Pass Soft Bloom Shaders (Bright Pass, 9-Tap Blur, Filmic Composite)
  // ---------------------------------------------------------------------------
  const BRIGHT_FS = `
    precision highp float;
    uniform sampler2D uScene;
    varying vec2 vUv;
    void main() {
      vec3 c = texture2D(uScene, vUv).rgb;
      float lum = dot(c, vec3(0.299, 0.587, 0.114));
      float mx = max(c.r, max(c.g, c.b));
      float energy = max(lum, mx * 0.82);
      float soft = smoothstep(0.46, 1.05, energy);
      gl_FragColor = vec4(c * soft, 1.0);
    }
  `;

  const BLUR_FS = `
    precision highp float;
    uniform sampler2D uTex;
    uniform vec2 uDir;
    varying vec2 vUv;
    void main() {
      vec3 sum = texture2D(uTex, vUv).rgb * 0.22702703;
      sum += texture2D(uTex, vUv + uDir * 1.38461538).rgb * 0.31621622;
      sum += texture2D(uTex, vUv - uDir * 1.38461538).rgb * 0.31621622;
      sum += texture2D(uTex, vUv + uDir * 3.23076923).rgb * 0.07027027;
      sum += texture2D(uTex, vUv - uDir * 3.23076923).rgb * 0.07027027;
      gl_FragColor = vec4(sum, 1.0);
    }
  `;

  const COMPOSITE_FS = `
    precision highp float;
    uniform sampler2D uScene;
    uniform sampler2D uBloom;
    uniform float uBloomStrength;
    varying vec2 vUv;

    vec3 acesFilm(vec3 x) {
      float a = 2.51;
      float b = 0.03;
      float c = 2.43;
      float d = 0.59;
      float e = 0.14;
      return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
    }

    void main() {
      vec3 scene = texture2D(uScene, vUv).rgb;
      vec3 bloom = texture2D(uBloom, vUv).rgb;
      vec3 combined = scene + bloom * uBloomStrength;
      vec3 mapped = mix(combined, acesFilm(combined * 1.12), 0.42);
      gl_FragColor = vec4(clamp(mapped, 0.0, 1.0), 1.0);
    }
  `;

  // ---------------------------------------------------------------------------
  // Compile Programs
  // ---------------------------------------------------------------------------
  const cosmosProg = createProgram(QUAD_VS, COSMOS_FS);
  const starProg = createProgram(STAR_VS, STAR_FS);
  const meshDepthProg = createProgram(MESH_DEPTH_VS, MESH_DEPTH_FS);
  const meshHoloProg = createProgram(MESH_HOLO_VS, MESH_HOLO_FS);
  const lineProg = createProgram(LINE_VS, LINE_FS);
  const pointProg = createProgram(POINT_VS, POINT_FS);
  const dustProg = createProgram(DUST_VS, DUST_FS);
  const brightProg = createProgram(QUAD_VS, BRIGHT_FS);
  const blurProg = createProgram(QUAD_VS, BLUR_FS);
  const compositeProg = createProgram(QUAD_VS, COMPOSITE_FS);

  const quadBuffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quadBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);

  // ---------------------------------------------------------------------------
  // Procedural 3,800 Realistic Blackbody Stars + 520 Trans-AM GN Dust Photons
  // ---------------------------------------------------------------------------
  function mulberry32(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  const STAR_COUNT = 3800;
  const starData = new Float32Array(STAR_COUNT * 9);
  const randStar = mulberry32(2007001);
  const starPalette = [
    [0.74, 0.86, 1.00],
    [0.90, 0.94, 1.00],
    [1.00, 0.99, 0.98],
    [1.00, 0.94, 0.86],
    [1.00, 0.84, 0.72],
    [1.00, 0.78, 0.90],
  ];
  for (let i = 0; i < STAR_COUNT; i++) {
    const o = i * 9;
    let sx, sy;
    if (randStar() < 0.34) {
      const along = (randStar() - 0.5) * 3.1;
      const across = (randStar() + randStar() - 1.0) * 0.42;
      sx = along * 0.88 - across * 0.48;
      sy = along * 0.38 + across * 0.86;
    } else {
      sx = (randStar() - 0.5) * 3.2;
      sy = (randStar() - 0.5) * 2.4;
    }
    const depth = 0.15 + randStar() * 0.85;
    const pRoll = randStar();
    const pal = pRoll < 0.22 ? starPalette[0]
      : pRoll < 0.52 ? starPalette[1]
      : pRoll < 0.78 ? starPalette[2]
      : pRoll < 0.90 ? starPalette[3]
      : pRoll < 0.96 ? starPalette[4]
      : starPalette[5];

    const mag = Math.pow(randStar(), 3.6);
    const size = 1.05 + mag * 5.2;
    const bright = 0.20 + mag * 0.88;

    starData[o] = sx;
    starData[o + 1] = sy;
    starData[o + 2] = depth;
    starData[o + 3] = pal[0];
    starData[o + 4] = pal[1];
    starData[o + 5] = pal[2];
    starData[o + 6] = size;
    starData[o + 7] = randStar();
    starData[o + 8] = bright;
  }
  const starBuffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, starBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, starData, gl.STATIC_DRAW);

  const DUST_COUNT = 520;
  const dustData = new Float32Array(DUST_COUNT * 4);
  const randDust = mulberry32(990000);
  for (let i = 0; i < DUST_COUNT; i++) {
    const o = i * 4;
    const angle = randDust() * Math.PI * 2;
    const rad = 0.35 + Math.pow(randDust(), 0.7) * 2.4;
    dustData[o] = Math.cos(angle) * rad;
    dustData[o + 1] = (randDust() - 0.5) * 3.6;
    dustData[o + 2] = Math.sin(angle) * rad * 0.65;
    dustData[o + 3] = randDust();
  }
  const dustBuffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, dustBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, dustData, gl.STATIC_DRAW);

  // ---------------------------------------------------------------------------
  // Offscreen FBOs for Multi-Pass Soft Bloom (Scene FBO has hardware Z-Buffer!)
  // ---------------------------------------------------------------------------
  let useBloom = true;
  let sceneFbo = null;
  let bloomFboA = null;
  let bloomFboB = null;

  function createRenderTarget(w, h, withDepth = false) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);

    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);

    let depthRb = null;
    if (withDepth) {
      depthRb = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, depthRb);
      gl.renderbufferStorage(gl.RENDERBUFFER, isWebGL2 ? gl.DEPTH_COMPONENT24 : gl.DEPTH_COMPONENT16, w, h);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depthRb);
      gl.bindRenderbuffer(gl.RENDERBUFFER, null);
    }

    const complete = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (!complete) {
      if (depthRb) gl.deleteRenderbuffer(depthRb);
      gl.deleteFramebuffer(fbo);
      gl.deleteTexture(tex);
      return null;
    }
    return { fbo, tex, depthRb, w, h };
  }

  function destroyTarget(t) {
    if (!t) return;
    if (t.depthRb) gl.deleteRenderbuffer(t.depthRb);
    gl.deleteFramebuffer(t.fbo);
    gl.deleteTexture(t.tex);
  }

  function rebuildFbos(w, h) {
    destroyTarget(sceneFbo);
    destroyTarget(bloomFboA);
    destroyTarget(bloomFboB);
    const bw = Math.max(64, Math.floor(w / 4));
    const bh = Math.max(64, Math.floor(h / 4));
    sceneFbo = createRenderTarget(w, h, true);
    bloomFboA = createRenderTarget(bw, bh, false);
    bloomFboB = createRenderTarget(bw, bh, false);
    useBloom = Boolean(sceneFbo && bloomFboA && bloomFboB);
  }

  // ---------------------------------------------------------------------------
  // Textures & GN00 v2 True Rigid-Body 3D Model Buffers
  // ---------------------------------------------------------------------------
  let cosmosTex = null;
  let cosmosReady = false;
  let cosmosSize = [1344, 756];

  let meshVbo = null;
  let meshIbo = null;
  let meshVertexCount = 0;
  let meshIndexCount = 0;

  let lineBuffer = null;
  let pointBuffer = null;
  let lineVertexCount = 0;
  let pointCount = 0;
  let binVersion = 0;
  let binReady = false;

  function loadImageTexture(url, onReady) {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.decoding = "async";
    img.onload = () => {
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
      onReady(tex, img);
    };
    img.onerror = () => {};
    img.src = url;
  }

  async function loadBinaryModel() {
    try {
      const response = await fetch("/assets/gn0000-holo.bin");
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const buf = await response.arrayBuffer();
      const view = new DataView(buf);
      const magic = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
      if (magic !== "GN00") throw new Error("Invalid GN00 binary header");
      binVersion = view.getUint32(4, true);
      if (binVersion !== 2) throw new Error(`Unsupported GN00 version: ${binVersion}`);

      meshVertexCount = view.getUint32(8, true);
      meshIndexCount = view.getUint32(12, true);
      lineVertexCount = view.getUint32(16, true);
      pointCount = view.getUint32(20, true);
      const sx = view.getFloat32(24, true) / 32767.0;
      const sy = view.getFloat32(28, true) / 32767.0;
      const sz = view.getFloat32(32, true) / 32767.0;

      let offset = 40;

      // Section 1: 3D Mesh Vertices (x, y, z, nx, ny, nz, zone, curv -> 8 floats = 32B stride)
      const meshFloats = new Float32Array(meshVertexCount * 8);
      for (let i = 0; i < meshVertexCount; i++) {
        const base = offset + i * 12;
        const o = i * 8;
        meshFloats[o]     = view.getInt16(base, true) * sx;
        meshFloats[o + 1] = view.getInt16(base + 2, true) * sy;
        meshFloats[o + 2] = view.getInt16(base + 4, true) * sz;
        meshFloats[o + 3] = view.getInt8(base + 6) / 127.0;
        meshFloats[o + 4] = view.getInt8(base + 7) / 127.0;
        meshFloats[o + 5] = view.getInt8(base + 8) / 127.0;
        meshFloats[o + 6] = view.getUint8(base + 9);
        meshFloats[o + 7] = view.getUint8(base + 10) / 255.0;
      }
      offset += meshVertexCount * 12;

      // Section 2: 3D Mesh Triangle Indices (uint16)
      const meshIndices = new Uint16Array(buf, offset, meshIndexCount);
      offset += meshIndexCount * 2;

      // Section 3: 3D Crease & Welded CAD Lines (x, y, z, zone, weight -> 5 floats = 20B stride)
      const lineFloats = new Float32Array(lineVertexCount * 5);
      for (let i = 0; i < lineVertexCount; i++) {
        const base = offset + i * 8;
        const o = i * 5;
        lineFloats[o]     = view.getInt16(base, true) * sx;
        lineFloats[o + 1] = view.getInt16(base + 2, true) * sy;
        lineFloats[o + 2] = view.getInt16(base + 4, true) * sz;
        lineFloats[o + 3] = view.getUint8(base + 6);
        lineFloats[o + 4] = view.getUint8(base + 7) / 255.0;
      }
      offset += lineVertexCount * 8;

      // Section 4: 48,000 Hi-Res 3D Surface Particles (x, y, z, nx, ny, nz, zone, weight, seed -> 9 floats)
      const ptFloats = new Float32Array(pointCount * 9);
      for (let i = 0; i < pointCount; i++) {
        const base = offset + i * 12;
        const o = i * 9;
        ptFloats[o]     = view.getInt16(base, true) * sx;
        ptFloats[o + 1] = view.getInt16(base + 2, true) * sy;
        ptFloats[o + 2] = view.getInt16(base + 4, true) * sz;
        ptFloats[o + 3] = view.getInt8(base + 6) / 127.0;
        ptFloats[o + 4] = view.getInt8(base + 7) / 127.0;
        ptFloats[o + 5] = view.getInt8(base + 8) / 127.0;
        ptFloats[o + 6] = view.getUint8(base + 9);
        ptFloats[o + 7] = view.getUint8(base + 10) / 255.0;
        ptFloats[o + 8] = view.getUint8(base + 11) / 255.0;
      }

      meshVbo = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, meshVbo);
      gl.bufferData(gl.ARRAY_BUFFER, meshFloats, gl.STATIC_DRAW);

      meshIbo = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, meshIbo);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, meshIndices, gl.STATIC_DRAW);

      lineBuffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, lineBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, lineFloats, gl.STATIC_DRAW);

      pointBuffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, pointBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, ptFloats, gl.STATIC_DRAW);

      binReady = true;
      if (!moving) renderOnce();
    } catch (err) {
      console.warn("Could not load GN-0000 3D hologram binary:", err);
    }
  }

  // ---------------------------------------------------------------------------
  // Dual-View Automatic Camera Presets (True Rigid 3D Perspective Orbit)
  //   - Veda (#veda): Dramatic upper-body close-up showcasing 3D head, V-fins,
  //     glowing Twin Eyes, Chest GN Condenser & Twin GN Drives
  //   - Translation (default): Full-body levitating rigid 3D projection
  // ---------------------------------------------------------------------------
  const PRESETS = {
    bust: {
      dist: 2.02,
      targetX: 0.0,
      targetY: 0.44,
      targetZ: 0.0,
      baseYaw: 0.0,
      pitch: 0.04,
      fovDeg: 38,
      viewScale: 1.05,
      cosmosZoom: 0.65,
    },
    full: {
      dist: 3.26,
      targetX: 0.0,
      targetY: -0.02,
      targetZ: 0.0,
      baseYaw: 0.0,
      pitch: 0.03,
      fovDeg: 39,
      viewScale: 0.94,
      cosmosZoom: 0.0,
    },
  };

  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  let viewMode = location.hash === "#veda" ? "bust" : "full";
  let moving = true;
  let activeTransAm = false;
  let transAmOverride = null;
  let transAmLevel = 0.0;
  let inferenceBusy = false;
  let focusDim = 1.0;

  let pointerTargetX = 0;
  let pointerTargetY = 0;
  let pointerX = 0;
  let pointerY = 0;

  const initPreset = PRESETS[viewMode];
  const cam = {
    dist: initPreset.dist,
    targetX: initPreset.targetX,
    targetY: initPreset.targetY,
    targetZ: initPreset.targetZ,
    yaw: initPreset.baseYaw,
    pitch: initPreset.pitch,
    fovDeg: initPreset.fovDeg,
    viewScale: initPreset.viewScale,
    cosmosZoom: initPreset.cosmosZoom,
    tabImpulse: 0,
  };

  const projMat = new Float32Array(16);
  const viewMat = new Float32Array(16);
  const mvpMat = new Float32Array(16);

  let width = 1;
  let height = 1;
  let dpr = 1;
  let rafId = null;
  let lastNow = performance.now();
  let lastRenderNow = 0;
  let simTime = 1.65;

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
    inferenceBusy = isTranscribing || isRefining || translating;

    const effective = transAmOverride !== null ? transAmOverride > 0.35 : activeTransAm;
    document.documentElement.dataset.transAm = effective ? "active" : "standby";
    if (!moving) renderOnce();
  }

  function syncStationCamera(isSwitch = false) {
    const nextMode = location.hash === "#veda" ? "bust" : "full";
    if (nextMode !== viewMode) {
      viewMode = nextMode;
      if (isSwitch) cam.tabImpulse = 0.55;
      if (!moving) renderOnce();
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
      rebuildFbos(width, height);
    }
    if (!moving) renderOnce();
  }

  function stepSimulation(dt) {
    const preset = PRESETS[viewMode];
    const smooth = 1.0 - Math.exp(-dt * 4.2);
    const fastSmooth = 1.0 - Math.exp(-dt * 6.5);

    cam.tabImpulse *= Math.exp(-dt * 2.4);

    const targetTrans = transAmOverride !== null ? transAmOverride : (activeTransAm ? 1.0 : 0.0);
    transAmLevel += (targetTrans - transAmLevel) * fastSmooth;

    const activeEl = document.activeElement;
    const isTyping = activeEl && activeEl.tagName === "TEXTAREA";
    const targetFocusDim = isTyping ? 0.86 : 1.0;
    focusDim += (targetFocusDim - focusDim) * smooth;

    const pTargetX = reducedMotion.matches ? 0 : pointerTargetX;
    const pTargetY = reducedMotion.matches ? 0 : pointerTargetY;
    pointerX += (pTargetX - pointerX) * fastSmooth;
    pointerY += (pTargetY - pointerY) * fastSmooth;

    // True rigid 3D orbital yaw (±24 deg) & pitch (±9 deg) driven smoothly by cursor + gentle zero-G drift
    const swayAmp = viewMode === "bust" ? 0.055 : 0.075;
    const swayYaw = Math.sin(simTime * 0.34) * swayAmp + cam.tabImpulse * 0.16;
    const targetYaw = preset.baseYaw + swayYaw + pointerX * 0.42;
    const targetPitch = preset.pitch - pointerY * 0.155 + Math.sin(simTime * 0.42) * 0.018;
    const targetDist = preset.dist + cam.tabImpulse * 0.20;

    cam.dist += (targetDist - cam.dist) * smooth;
    cam.targetX += (preset.targetX - cam.targetX) * smooth;
    cam.targetY += (preset.targetY - cam.targetY) * smooth;
    cam.targetZ += (preset.targetZ - cam.targetZ) * smooth;
    cam.yaw += (targetYaw - cam.yaw) * smooth;
    cam.pitch += (targetPitch - cam.pitch) * smooth;
    cam.fovDeg += (preset.fovDeg - cam.fovDeg) * smooth;
    cam.viewScale += (preset.viewScale - cam.viewScale) * smooth;
    cam.cosmosZoom += (preset.cosmosZoom - cam.cosmosZoom) * smooth;
  }

  function bindFullscreenQuad(prog) {
    gl.useProgram(prog);
    gl.bindBuffer(gl.ARRAY_BUFFER, quadBuffer);
    const loc = gl.getAttribLocation(prog, "aPos");
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  }

  function renderSceneContent(targetW, targetH) {
    gl.viewport(0, 0, targetW, targetH);
    gl.colorMask(true, true, true, true);
    gl.depthMask(true);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.clearColor(0.012, 0.008, 0.024, 1.0);
    gl.clearDepth(1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    const aspect = targetW / Math.max(1, targetH);

    // 1. Deep-Space Astrophotography Milky Way Backdrop
    bindFullscreenQuad(cosmosProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, cosmosTex);
    gl.uniform1i(gl.getUniformLocation(cosmosProg, "uCosmosTex"), 0);
    gl.uniform1f(gl.getUniformLocation(cosmosProg, "uHasCosmos"), cosmosReady ? 1.0 : 0.0);
    gl.uniform2f(gl.getUniformLocation(cosmosProg, "uResolution"), targetW, targetH);
    gl.uniform2f(gl.getUniformLocation(cosmosProg, "uTexSize"), cosmosSize[0], cosmosSize[1]);
    gl.uniform2f(gl.getUniformLocation(cosmosProg, "uParallax"), pointerX, pointerY);
    gl.uniform1f(gl.getUniformLocation(cosmosProg, "uTime"), simTime);
    gl.uniform1f(gl.getUniformLocation(cosmosProg, "uTransAm"), transAmLevel);
    gl.uniform1f(gl.getUniformLocation(cosmosProg, "uZoom"), cam.cosmosZoom);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    // Enable pure additive luminous blending for stars & 3D hologram
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);

    // 2. 3,800 Twinkling 3D Depth Stars
    gl.useProgram(starProg);
    gl.bindBuffer(gl.ARRAY_BUFFER, starBuffer);
    const sPos = gl.getAttribLocation(starProg, "aPos");
    const sCol = gl.getAttribLocation(starProg, "aColor");
    const sPar = gl.getAttribLocation(starProg, "aParams");
    gl.enableVertexAttribArray(sPos);
    gl.vertexAttribPointer(sPos, 3, gl.FLOAT, false, 36, 0);
    gl.enableVertexAttribArray(sCol);
    gl.vertexAttribPointer(sCol, 3, gl.FLOAT, false, 36, 12);
    gl.enableVertexAttribArray(sPar);
    gl.vertexAttribPointer(sPar, 3, gl.FLOAT, false, 36, 24);
    gl.uniform2f(gl.getUniformLocation(starProg, "uParallax"), pointerX, pointerY);
    gl.uniform1f(gl.getUniformLocation(starProg, "uTime"), simTime);
    gl.uniform1f(gl.getUniformLocation(starProg, "uPixelRatio"), dpr);
    gl.uniform1f(gl.getUniformLocation(starProg, "uAspect"), aspect);
    gl.uniform1f(gl.getUniformLocation(starProg, "uZoom"), cam.cosmosZoom);
    gl.drawArrays(gl.POINTS, 0, STAR_COUNT);
    gl.disableVertexAttribArray(sPos);
    gl.disableVertexAttribArray(sCol);
    gl.disableVertexAttribArray(sPar);

    // Build True 3D Perspective Camera Matrix (projection * view)
    const responsiveFov = aspect < 1.15 ? cam.fovDeg + (1.15 - aspect) * 16 : cam.fovDeg;
    mat4Perspective(projMat, (responsiveFov * Math.PI) / 180, aspect, 0.1, 20.0);
    const cosP = Math.cos(cam.pitch);
    const eye = [
      cam.targetX + Math.sin(cam.yaw) * cosP * cam.dist,
      cam.targetY + Math.sin(cam.pitch) * cam.dist,
      cam.targetZ + Math.cos(cam.yaw) * cosP * cam.dist,
    ];
    mat4LookAt(viewMat, eye, [cam.targetX, cam.targetY, cam.targetZ], [0, 1, 0]);
    mat4Multiply(mvpMat, projMat, viewMat);

    // World-space Y laser scanner wave & subtle zero-G levitation
    const scanSpeed = 0.21 + transAmLevel * 0.14;
    const scanPhase = (simTime * scanSpeed) % 1.0;
    const scanY = 1.18 - scanPhase * 2.38;
    const floatY = Math.sin(simTime * 0.92) * 0.020;

    // 3. True Rigid-Body 3D GN-0000 Mesh (Hardware Z-Prepass + Hollow X-Ray + Front Fresnel Shell)
    if (binReady && meshVbo && meshIbo && meshIndexCount > 0) {
      gl.enable(gl.DEPTH_TEST);
      gl.enable(gl.CULL_FACE);

      // 3a. Depth-Only Pre-Pass (locks exact rigid 3D front surface into hardware Z-buffer)
      gl.colorMask(false, false, false, false);
      gl.depthMask(true);
      gl.depthFunc(gl.LEQUAL);
      gl.cullFace(gl.BACK);
      gl.disable(gl.BLEND);

      gl.useProgram(meshDepthProg);
      gl.bindBuffer(gl.ARRAY_BUFFER, meshVbo);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, meshIbo);
      const mdPos = gl.getAttribLocation(meshDepthProg, "aPos");
      gl.enableVertexAttribArray(mdPos);
      gl.vertexAttribPointer(mdPos, 3, gl.FLOAT, false, 32, 0);
      gl.uniformMatrix4fv(gl.getUniformLocation(meshDepthProg, "uMVP"), false, mvpMat);
      gl.uniform1f(gl.getUniformLocation(meshDepthProg, "uFloatY"), floatY);
      gl.drawElements(gl.TRIANGLES, meshIndexCount, gl.UNSIGNED_SHORT, 0);
      gl.disableVertexAttribArray(mdPos);

      // 3b & 3c. Translucent Hollow 3D Hologram Shell (Back X-Ray Echo + Front Crisp Fresnel)
      gl.colorMask(true, true, true, true);
      gl.depthMask(false);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);

      gl.useProgram(meshHoloProg);
      gl.bindBuffer(gl.ARRAY_BUFFER, meshVbo);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, meshIbo);
      const mPos = gl.getAttribLocation(meshHoloProg, "aPos");
      const mNor = gl.getAttribLocation(meshHoloProg, "aNormal");
      const mZon = gl.getAttribLocation(meshHoloProg, "aZone");
      const mCrv = gl.getAttribLocation(meshHoloProg, "aCurv");
      gl.enableVertexAttribArray(mPos);
      gl.vertexAttribPointer(mPos, 3, gl.FLOAT, false, 32, 0);
      gl.enableVertexAttribArray(mNor);
      gl.vertexAttribPointer(mNor, 3, gl.FLOAT, false, 32, 12);
      gl.enableVertexAttribArray(mZon);
      gl.vertexAttribPointer(mZon, 1, gl.FLOAT, false, 32, 24);
      gl.enableVertexAttribArray(mCrv);
      gl.vertexAttribPointer(mCrv, 1, gl.FLOAT, false, 32, 28);

      gl.uniformMatrix4fv(gl.getUniformLocation(meshHoloProg, "uMVP"), false, mvpMat);
      gl.uniform3f(gl.getUniformLocation(meshHoloProg, "uCameraPos"), eye[0], eye[1], eye[2]);
      gl.uniform1f(gl.getUniformLocation(meshHoloProg, "uTime"), simTime);
      gl.uniform1f(gl.getUniformLocation(meshHoloProg, "uScanY"), scanY);
      gl.uniform1f(gl.getUniformLocation(meshHoloProg, "uFloatY"), floatY);
      gl.uniform1f(gl.getUniformLocation(meshHoloProg, "uTransAm"), transAmLevel);
      gl.uniform1f(gl.getUniformLocation(meshHoloProg, "uFocusDim"), focusDim);

      const uLayerAlphaLoc = gl.getUniformLocation(meshHoloProg, "uLayerAlpha");

      // Back interior hollow X-ray whisper (proves hollow 3D CAD volume without muddying front)
      gl.cullFace(gl.FRONT);
      gl.depthFunc(gl.GREATER);
      gl.uniform1f(uLayerAlphaLoc, 0.085);
      gl.drawElements(gl.TRIANGLES, meshIndexCount, gl.UNSIGNED_SHORT, 0);

      // Front razor-sharp 3D Fresnel + Curvature holographic armor
      gl.cullFace(gl.BACK);
      gl.depthFunc(gl.LEQUAL);
      gl.uniform1f(uLayerAlphaLoc, 1.0);
      gl.drawElements(gl.TRIANGLES, meshIndexCount, gl.UNSIGNED_SHORT, 0);

      gl.disableVertexAttribArray(mPos);
      gl.disableVertexAttribArray(mNor);
      gl.disableVertexAttribArray(mZon);
      gl.disableVertexAttribArray(mCrv);
      gl.disable(gl.CULL_FACE);
    }

    // 4. Crisp 3D Mechanical Crease & Welded CAD Reticle Lines (15,513 real 3D segments)
    if (binReady && lineBuffer && lineVertexCount > 0) {
      gl.enable(gl.DEPTH_TEST);
      gl.depthMask(false);
      gl.useProgram(lineProg);
      gl.bindBuffer(gl.ARRAY_BUFFER, lineBuffer);
      const lPos = gl.getAttribLocation(lineProg, "aPos");
      const lZone = gl.getAttribLocation(lineProg, "aZone");
      const lWeight = gl.getAttribLocation(lineProg, "aWeight");
      gl.enableVertexAttribArray(lPos);
      gl.vertexAttribPointer(lPos, 3, gl.FLOAT, false, 20, 0);
      gl.enableVertexAttribArray(lZone);
      gl.vertexAttribPointer(lZone, 1, gl.FLOAT, false, 20, 12);
      gl.enableVertexAttribArray(lWeight);
      gl.vertexAttribPointer(lWeight, 1, gl.FLOAT, false, 20, 16);

      gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, "uMVP"), false, mvpMat);
      gl.uniform1f(gl.getUniformLocation(lineProg, "uScanY"), scanY);
      gl.uniform1f(gl.getUniformLocation(lineProg, "uFloatY"), floatY);
      gl.uniform1f(gl.getUniformLocation(lineProg, "uTransAm"), transAmLevel);
      gl.uniform1f(gl.getUniformLocation(lineProg, "uFocusDim"), focusDim);
      const uLineBiasLoc = gl.getUniformLocation(lineProg, "uDepthBias");
      const uLineAlphaLoc = gl.getUniformLocation(lineProg, "uLayerAlpha");

      // Faint occluded CAD ghost wireframe behind front armor
      gl.depthFunc(gl.GREATER);
      gl.uniform1f(uLineBiasLoc, 0.0);
      gl.uniform1f(uLineAlphaLoc, 0.08);
      gl.drawArrays(gl.LINES, 0, lineVertexCount);

      // Crisp front-visible mechanical creases, glowing Eyes, Chest Condenser & Twin GN Drives
      gl.depthFunc(gl.LEQUAL);
      gl.uniform1f(uLineBiasLoc, 0.0022);
      gl.uniform1f(uLineAlphaLoc, 1.0);
      gl.drawArrays(gl.LINES, 0, lineVertexCount);

      gl.disableVertexAttribArray(lPos);
      gl.disableVertexAttribArray(lZone);
      gl.disableVertexAttribArray(lWeight);
    }

    // 5. 48,000 Hi-Res Rigid 3D Surface Particles & Twin GN Drive Emitter Streams
    if (binReady && pointBuffer && pointCount > 0) {
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(false);

      gl.useProgram(pointProg);
      gl.bindBuffer(gl.ARRAY_BUFFER, pointBuffer);
      const pPos = gl.getAttribLocation(pointProg, "aPos");
      const pNor = gl.getAttribLocation(pointProg, "aNormal");
      const pZone = gl.getAttribLocation(pointProg, "aZone");
      const pWgt = gl.getAttribLocation(pointProg, "aWeight");
      const pSeed = gl.getAttribLocation(pointProg, "aSeed");
      gl.enableVertexAttribArray(pPos);
      gl.vertexAttribPointer(pPos, 3, gl.FLOAT, false, 36, 0);
      gl.enableVertexAttribArray(pNor);
      gl.vertexAttribPointer(pNor, 3, gl.FLOAT, false, 36, 12);
      gl.enableVertexAttribArray(pZone);
      gl.vertexAttribPointer(pZone, 1, gl.FLOAT, false, 36, 24);
      gl.enableVertexAttribArray(pWgt);
      gl.vertexAttribPointer(pWgt, 1, gl.FLOAT, false, 36, 28);
      gl.enableVertexAttribArray(pSeed);
      gl.vertexAttribPointer(pSeed, 1, gl.FLOAT, false, 36, 32);

      gl.uniformMatrix4fv(gl.getUniformLocation(pointProg, "uMVP"), false, mvpMat);
      gl.uniform3f(gl.getUniformLocation(pointProg, "uCameraPos"), eye[0], eye[1], eye[2]);
      gl.uniform1f(gl.getUniformLocation(pointProg, "uTime"), simTime);
      gl.uniform1f(gl.getUniformLocation(pointProg, "uScanY"), scanY);
      gl.uniform1f(gl.getUniformLocation(pointProg, "uTransAm"), transAmLevel);
      gl.uniform1f(gl.getUniformLocation(pointProg, "uFloatY"), floatY);
      gl.uniform1f(gl.getUniformLocation(pointProg, "uPixelRatio"), dpr);
      gl.uniform1f(gl.getUniformLocation(pointProg, "uViewScale"), cam.viewScale);
      gl.uniform1f(gl.getUniformLocation(pointProg, "uFocusDim"), focusDim);
      gl.drawArrays(gl.POINTS, 0, pointCount);

      gl.disableVertexAttribArray(pPos);
      gl.disableVertexAttribArray(pNor);
      gl.disableVertexAttribArray(pZone);
      gl.disableVertexAttribArray(pWgt);
      gl.disableVertexAttribArray(pSeed);
    }

    // 6. Floating Foreground Trans-AM GN Light Dust (520 Bokeh Photons)
    gl.disable(gl.DEPTH_TEST);
    gl.useProgram(dustProg);
    gl.bindBuffer(gl.ARRAY_BUFFER, dustBuffer);
    const dPos = gl.getAttribLocation(dustProg, "aPos");
    const dSeed = gl.getAttribLocation(dustProg, "aSeed");
    gl.enableVertexAttribArray(dPos);
    gl.vertexAttribPointer(dPos, 3, gl.FLOAT, false, 16, 0);
    gl.enableVertexAttribArray(dSeed);
    gl.vertexAttribPointer(dSeed, 1, gl.FLOAT, false, 16, 12);
    gl.uniformMatrix4fv(gl.getUniformLocation(dustProg, "uMVP"), false, mvpMat);
    gl.uniform1f(gl.getUniformLocation(dustProg, "uTime"), simTime);
    gl.uniform1f(gl.getUniformLocation(dustProg, "uTransAm"), transAmLevel);
    gl.uniform1f(gl.getUniformLocation(dustProg, "uPixelRatio"), dpr);
    gl.drawArrays(gl.POINTS, 0, DUST_COUNT);
    gl.disableVertexAttribArray(dPos);
    gl.disableVertexAttribArray(dSeed);
  }

  function drawFrame() {
    if (width < 2 || height < 2) return;

    if (!useBloom) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      renderSceneContent(width, height);
      return;
    }

    // Pass 1: Render full 3D scene into offscreen Scene FBO (with hardware Z-buffer)
    gl.bindFramebuffer(gl.FRAMEBUFFER, sceneFbo.fbo);
    renderSceneContent(sceneFbo.w, sceneFbo.h);

    // Pass 2: Extract luminous highlights into 1/4-res bloomFboA
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.BLEND);
    gl.bindFramebuffer(gl.FRAMEBUFFER, bloomFboA.fbo);
    gl.viewport(0, 0, bloomFboA.w, bloomFboA.h);
    bindFullscreenQuad(brightProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, sceneFbo.tex);
    gl.uniform1i(gl.getUniformLocation(brightProg, "uScene"), 0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    // Pass 3a: Horizontal 9-tap Gaussian blur -> bloomFboB
    gl.bindFramebuffer(gl.FRAMEBUFFER, bloomFboB.fbo);
    gl.viewport(0, 0, bloomFboB.w, bloomFboB.h);
    bindFullscreenQuad(blurProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, bloomFboA.tex);
    gl.uniform1i(gl.getUniformLocation(blurProg, "uTex"), 0);
    gl.uniform2f(gl.getUniformLocation(blurProg, "uDir"), 1.35 / bloomFboA.w, 0.0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    // Pass 3b: Vertical 9-tap Gaussian blur -> bloomFboA
    gl.bindFramebuffer(gl.FRAMEBUFFER, bloomFboA.fbo);
    gl.viewport(0, 0, bloomFboA.w, bloomFboA.h);
    gl.bindTexture(gl.TEXTURE_2D, bloomFboB.tex);
    gl.uniform2f(gl.getUniformLocation(blurProg, "uDir"), 0.0, 1.35 / bloomFboB.h);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    // Pass 4: Final Screen Composite + Filmic Tone Mapping
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, width, height);
    bindFullscreenQuad(compositeProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, sceneFbo.tex);
    gl.uniform1i(gl.getUniformLocation(compositeProg, "uScene"), 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, bloomFboA.tex);
    gl.uniform1i(gl.getUniformLocation(compositeProg, "uBloom"), 1);
    gl.uniform1f(gl.getUniformLocation(compositeProg, "uBloomStrength"), 0.25 + transAmLevel * 0.18);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  function renderOnce() {
    stepSimulation(0.016);
    drawFrame();
  }

  function tick(now) {
    rafId = null;
    if (!moving || document.hidden) return;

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
  // Event Listeners & State Synchronization
  // ---------------------------------------------------------------------------
  window.addEventListener("resize", resize);
  window.addEventListener("hashchange", () => syncStationCamera(true));
  document.addEventListener("visibilitychange", scheduleLoop);

  window.addEventListener("pointermove", (event) => {
    if (reducedMotion.matches) return;
    pointerTargetX = Math.max(-1, Math.min(1, (event.clientX / Math.max(1, window.innerWidth) - 0.5) * 2.0));
    pointerTargetY = Math.max(-1, Math.min(1, (event.clientY / Math.max(1, window.innerHeight) - 0.5) * 2.0));
  }, { passive: true });

  window.addEventListener("pointerleave", () => {
    pointerTargetX = 0;
    pointerTargetY = 0;
  }, { passive: true });

  document.addEventListener("orbit-motion-change", (event) => {
    moving = Boolean(event.detail?.moving);
    if (!moving) renderOnce();
    scheduleLoop();
  });

  document.addEventListener("veda-state", syncAppStates);
  const translatorForm = document.querySelector("#translator");
  const vedaPanel = document.querySelector("#veda-panel");
  const observer = new MutationObserver(syncAppStates);
  if (translatorForm) observer.observe(translatorForm, { attributes: true, attributeFilter: ["data-translating"] });
  if (vedaPanel) observer.observe(vedaPanel, { attributes: true, attributeFilter: ["data-state", "data-refining"] });

  document.addEventListener("focusin", () => { if (!moving) renderOnce(); });
  document.addEventListener("focusout", () => { if (!moving) renderOnce(); });

  canvas.addEventListener("webglcontextlost", (event) => {
    event.preventDefault();
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  });

  // Boot assets & engine
  let initialPref = null;
  try { initialPref = localStorage.getItem("orbit-motion"); } catch { /* Optional */ }
  moving = initialPref ? initialPref === "on" : !reducedMotion.matches;

  resize();
  syncStationCamera(false);
  syncAppStates();
  renderOnce();
  scheduleLoop();

  loadImageTexture("/assets/cosmos-milkyway.webp", (tex, img) => {
    cosmosTex = tex;
    cosmosSize = [img.naturalWidth || 1344, img.naturalHeight || 756];
    cosmosReady = true;
    if (!moving) renderOnce();
  });

  loadBinaryModel();

  // Deterministic inspection hook for automated multi-angle visual QA
  window.__holo00 = {
    setView(mode, immediate = false) {
      if (mode !== "bust" && mode !== "full") return;
      viewMode = mode;
      if (immediate) {
        const p = PRESETS[viewMode];
        cam.dist = p.dist;
        cam.targetX = p.targetX;
        cam.targetY = p.targetY;
        cam.targetZ = p.targetZ;
        cam.yaw = p.baseYaw + pointerX * 0.42;
        cam.pitch = p.pitch - pointerY * 0.155;
        cam.fovDeg = p.fovDeg;
        cam.viewScale = p.viewScale;
        cam.cosmosZoom = p.cosmosZoom;
        cam.tabImpulse = 0;
        drawFrame();
      }
    },
    setPointer(nx, ny = 0, immediate = false) {
      pointerTargetX = Math.max(-1, Math.min(1, Number(nx) || 0));
      pointerTargetY = Math.max(-1, Math.min(1, Number(ny) || 0));
      if (immediate) {
        pointerX = pointerTargetX;
        pointerY = pointerTargetY;
        const p = PRESETS[viewMode];
        cam.yaw = p.baseYaw + pointerX * 0.42;
        cam.pitch = p.pitch - pointerY * 0.155;
        drawFrame();
      }
    },
    setTransAm(level) {
      transAmOverride = level === null ? null : Math.max(0, Math.min(1, Number(level)));
      if (transAmOverride !== null) transAmLevel = transAmOverride;
      syncAppStates();
      drawFrame();
    },
    getState() {
      return {
        ready: cosmosReady && binReady,
        cosmosReady,
        binReady,
        binVersion,
        uses2DTexture: false,
        useBloom,
        isWebGL2,
        viewMode,
        meshVertices: meshVertexCount,
        meshTriangles: Math.floor(meshIndexCount / 3),
        lineVertices: lineVertexCount,
        points: pointCount,
        stars: STAR_COUNT,
        yawDeg: Number(((cam.yaw * 180) / Math.PI).toFixed(2)),
        pitchDeg: Number(((cam.pitch * 180) / Math.PI).toFixed(2)),
        transAmLevel,
        inferenceBusy,
        moving,
      };
    },
  };
})();
