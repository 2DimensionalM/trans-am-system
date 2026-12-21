(() => {
  const canvas = document.querySelector("#holo-canvas");
  if (!canvas) return;

  const gl =
    canvas.getContext("webgl2", { alpha: false, antialias: true, powerPreference: "high-performance" }) ||
    canvas.getContext("webgl", { alpha: false, antialias: true, powerPreference: "high-performance" });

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

      // Cover scaling + gentle cosmic breathing zoom & parallax
      vec2 centered = vUv - 0.5;
      float scale = max(screenAspect.x / texAspect.x, 1.0);
      vec2 coverUv = centered * vec2(screenAspect.x / (texAspect.x * scale), 1.0 / scale);

      // Subtle camera zoom & slow drift across the Milky Way
      float zoomFactor = 0.90 - uZoom * 0.04;
      vec2 drift = vec2(sin(uTime * 0.018) * 0.012, cos(uTime * 0.014) * 0.008);
      vec2 uv = coverUv * zoomFactor + 0.5 + drift - uParallax * 0.018;
      uv = clamp(uv, 0.002, 0.998);

      vec3 col = vec3(0.014, 0.010, 0.028);
      if (uHasCosmos > 0.5) {
        vec3 astro = texture2D(uCosmosTex, vec2(uv.x, 1.0 - uv.y)).rgb;
        // Preserve authentic deep-space astrophotography blacks & crisp star contrast
        astro = pow(max(astro, vec3(0.0)), vec3(1.06));
        col = astro * 0.88;
      }

      // Extremely restrained rose-nebula ambient warmth near center & Trans-AM energy lift
      float r2 = dot(centered * vec2(1.15, 1.0), centered * vec2(1.15, 1.0));
      vec3 roseAura = vec3(0.24, 0.04, 0.14) * exp(-r2 * 4.2) * (0.28 + 0.55 * uTransAm);
      col += roseAura;

      // Gentle vignette keeping the foreground UI effortlessly crisp without hiding the Milky Way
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
    attribute vec3 aParams; // x: size, y: phase, z: brightness

    uniform vec2 uParallax;
    uniform float uTime;
    uniform float uPixelRatio;
    uniform float uAspect;
    uniform float uZoom;

    varying vec3 vColor;
    varying float vBright;
    varying float vSpike;

    void main() {
      // Subtle slow celestial drift + depth-stratified parallax
      float depth = aPos.z; // 0.15 (far) .. 1.0 (near)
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

      // Subpixel pinpoint astronomical star core + soft halo
      float core = exp(-d2 * 96.0);
      float halo = exp(-d2 * 22.0) * 0.38;

      // Delicate 4-point diffraction spikes ONLY on the brightest stars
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
  // 3. 3D Displaced Relief GN-0000 Hologram Mesh Shader (Additive Over Cosmos!)
  // ---------------------------------------------------------------------------
  const RELIEF_VS = `
    precision highp float;
    attribute vec3 aPos;
    attribute vec2 aUv;
    attribute float aDepth;

    uniform mat4 uMVP;
    uniform float uTime;
    uniform float uFloatY;
    uniform float uScanY;

    varying vec2 vUv;
    varying float vY;
    varying float vDepthVal;
    varying float vScan;
    varying float vEdgeFade;

    void main() {
      vec3 p = aPos;
      // Subtle zero-G holographic breathing levitation
      p.y += uFloatY;
      float micro = sin(uTime * 1.4 + p.y * 3.4) * 0.0022;
      p.x *= (1.0 + micro);

      gl_Position = uMVP * vec4(p, 1.0);
      vUv = aUv;
      vY = p.y;
      vDepthVal = aDepth;

      // Dual-band Trans-AM holographic laser scanner wave
      float dScan = p.y - uScanY;
      float lead = exp(-pow(dScan * 13.5, 2.0));
      float trail = smoothstep(-0.36, 0.0, dScan) * smoothstep(0.05, -0.01, dScan) * 0.45;
      vScan = clamp(lead + trail, 0.0, 1.3);

      // Soft outer texture border feather so quad edges are never visible
      vec2 edge = smoothstep(0.0, 0.035, aUv) * smoothstep(1.0, 0.965, aUv);
      vEdgeFade = edge.x * edge.y;
    }
  `;

  const RELIEF_FS = `
    precision highp float;
    uniform sampler2D uHoloTex;
    uniform float uTime;
    uniform float uTransAm;
    uniform float uFocusDim;
    uniform vec2 uParallax;

    varying vec2 vUv;
    varying float vY;
    varying float vDepthVal;
    varying float vScan;
    varying float vEdgeFade;

    void main() {
      // Micro depth-parallax UV refinement for extra crisp 3D relief sensation
      vec2 pUv = vUv + uParallax * ((vDepthVal - 0.45) * 0.016);
      vec4 sampleVal = texture2D(uHoloTex, clamp(pUv, 0.002, 0.998));
      vec3 holo = sampleVal.rgb;

      float energy = max(holo.r, max(holo.g, holo.b));
      if (energy < 0.025) discard;

      // Fine horizontal holographic scanlines + living carrier shimmer
      float scanLines = 0.86 + 0.14 * sin(vY * 220.0 - uTime * 5.2);
      float microFlicker = 0.96 + 0.04 * sin(uTime * 11.0 + vY * 28.0);

      // Subtle holographic chromatic edge dispersion along scanner wave
      vec3 shifted = texture2D(uHoloTex, clamp(pUv + vec2(0.0018 * (0.35 + vScan), 0.0), 0.002, 0.998)).rgb;
      holo = mix(holo, max(holo, shifted * vec3(1.05, 0.84, 1.02)), 0.25 + 0.35 * vScan);

      // Enforce pure haute Trans-AM pink luminous grading while preserving razor-sharp line contrast
      float lum = dot(holo, vec3(0.32, 0.48, 0.20));
      vec3 deepRose = vec3(0.76, 0.11, 0.42);
      vec3 transPink = vec3(0.98, 0.34, 0.68);
      vec3 sakuraWhite = vec3(1.00, 0.86, 0.94);

      // Gentle contrast curve keeps dark hollow panels translucent so Milky Way stars shine through
      vec3 crispHolo = pow(max(holo, vec3(0.0)), vec3(1.22));
      vec3 graded = mix(deepRose, transPink, smoothstep(0.08, 0.56, energy));
      graded = mix(graded, sakuraWhite, smoothstep(0.68, 0.98, lum));
      vec3 col = mix(crispHolo * vec3(1.04, 0.90, 1.00), graded, 0.32);

      // Laser scanner wave crisply highlights armor wireframe, face mask, eyes & chest condenser
      float scanGlow = vScan * smoothstep(0.10, 0.55, energy);
      col = mix(col, vec3(1.0, 0.93, 0.98), clamp(scanGlow * 0.48, 0.0, 0.72));

      float boost = (0.76 + uTransAm * 0.24) * (1.0 + scanGlow * 0.58) * scanLines * microFlicker * uFocusDim;
      vec3 outCol = col * boost * vEdgeFade * smoothstep(0.04, 0.14, energy);

      gl_FragColor = vec4(outCol, 1.0);
    }
  `;

  // ---------------------------------------------------------------------------
  // 4. Crisp 3D Hologram Edge Lines Shader (gl.LINES, Additive Spark Layer)
  // ---------------------------------------------------------------------------
  const LINE_VS = `
    precision highp float;
    attribute vec3 aPos;
    attribute float aZone;
    attribute float aWeight;

    uniform mat4 uMVP;
    uniform float uTime;
    uniform float uScanY;
    uniform float uFloatY;

    varying float vZone;
    varying float vWeight;
    varying float vScan;

    void main() {
      vec3 p = aPos;
      p.y += uFloatY;
      p.z += 0.008; // Lift slightly forward of relief shell so scanner highlights pop crisply
      gl_Position = uMVP * vec4(p, 1.0);
      vZone = aZone;
      vWeight = aWeight;
      float dScan = p.y - uScanY;
      vScan = clamp(exp(-pow(dScan * 14.0, 2.0)) + smoothstep(-0.32, 0.0, dScan) * smoothstep(0.05, -0.01, dScan) * 0.4, 0.0, 1.3);
    }
  `;

  const LINE_FS = `
    precision highp float;
    uniform float uTransAm;
    uniform float uFocusDim;

    varying float vZone;
    varying float vWeight;
    varying float vScan;

    void main() {
      vec3 pink = vec3(1.00, 0.40, 0.74);
      vec3 hot = vec3(1.00, 0.92, 0.97);
      vec3 col = mix(pink, hot, clamp(0.18 + vScan * 0.68 + step(2.5, vZone) * 0.24, 0.0, 0.90));
      float alpha = vWeight * (0.045 + vScan * 0.34) * (0.88 + uTransAm * 0.35) * uFocusDim;
      gl_FragColor = vec4(col * alpha, alpha);
    }
  `;

  // ---------------------------------------------------------------------------
  // 5. 38,000 Living 3D Hologram Particles & Twin GN Drive Streams Shader
  // ---------------------------------------------------------------------------
  const POINT_VS = `
    precision highp float;
    attribute vec3 aPos;
    attribute vec3 aNormal;
    attribute float aZone;
    attribute float aWeight;
    attribute float aSeed;

    uniform mat4 uMVP;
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

    void main() {
      vec3 p = aPos;
      vec3 n = normalize(aNormal + vec3(0.0001));
      float phase = aSeed * 6.2831853;
      float t = uTime * (0.9 + uTransAm * 0.48);

      // Living breathing displacement: particles subtly shimmer & drift around the 3D armor
      vec3 swirl = vec3(
        sin(t * 1.12 + phase + p.y * 5.2),
        cos(t * 0.86 + phase * 1.3 + p.x * 4.8),
        sin(t * 1.04 + phase * 1.7 + p.z * 4.5)
      );
      float breatheWave = pow(max(0.0, sin(p.y * 2.6 - uTime * 0.95 + aSeed * 3.1)), 5.0);
      float driftAmp = 0.0028 + breatheWave * (0.011 + uTransAm * 0.010);
      p += swirl * (0.0024 + uTransAm * 0.0018) + n * driftAmp;

      // Twin GN Drives (zone 4): ~42% of particles stream gracefully outward into space!
      float streamFade = 1.0;
      float isStream = step(0.58, aSeed) * step(3.5, aZone);
      if (isStream > 0.5) {
        float life = fract(uTime * (0.30 + uTransAm * 0.24) + aSeed * 4.37);
        float ease = life * (1.28 - 0.28 * life);
        float side = aPos.x >= 0.0 ? 1.0 : -1.0;
        vec3 emitDir = normalize(vec3(side * (0.78 + 0.35 * sin(phase)), 0.36 + 0.24 * cos(phase * 1.4), -0.18 + 0.32 * sin(phase * 2.1)));
        vec3 curl = vec3(
          sin(life * 6.8 + phase) * 0.045,
          life * 0.13,
          cos(life * 5.9 + phase) * 0.045
        );
        p += emitDir * (ease * (0.42 + uTransAm * 0.22)) + curl * ease;
        streamFade = smoothstep(0.0, 0.10, life) * (1.0 - smoothstep(0.42, 1.0, life));
      }

      // Subtle detached micro-photon rise from body (~8% of particles gently lift & fade)
      float isMist = step(0.92, aSeed) * (1.0 - step(3.5, aZone));
      if (isMist > 0.5) {
        float life = fract(uTime * (0.20 + uTransAm * 0.14) + aSeed * 7.13);
        p += vec3(sin(life * 5.0 + phase) * 0.03, life * 0.16, cos(life * 4.2 + phase) * 0.04);
        streamFade = smoothstep(0.0, 0.14, life) * (1.0 - smoothstep(0.48, 1.0, life));
      }

      p.y += uFloatY;
      vec4 clip = uMVP * vec4(p, 1.0);
      gl_Position = clip;

      float dScan = p.y - uScanY;
      float scan = clamp(exp(-pow(dScan * 13.0, 2.0)) + smoothstep(-0.34, 0.0, dScan) * smoothstep(0.05, -0.01, dScan) * 0.42, 0.0, 1.25);
      float twinkle = 0.62 + 0.38 * sin(uTime * 2.9 + phase * 3.7);

      float baseSize = 1.45;
      if (aZone > 3.5) baseSize = 2.25;
      else if (aZone > 2.5) baseSize = 2.15;
      else if (aZone > 1.5) baseSize = 1.65;

      float persp = (baseSize * (0.72 + aWeight * 0.45) + scan * 1.45 + isStream * 1.55) * uViewScale * uPixelRatio / max(clip.w, 0.5);
      gl_PointSize = clamp(persp, 1.0, 7.5 * uPixelRatio);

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

    void main() {
      vec2 uv = gl_PointCoord - vec2(0.5);
      float d2 = dot(uv, uv);
      if (d2 > 0.25) discard;

      float halo = exp(-d2 * 18.0);
      float core = exp(-d2 * 66.0);
      float shape = halo * 0.62 + core * 0.78;

      vec3 deepPink = vec3(0.95, 0.18, 0.56);
      vec3 transPink = vec3(1.00, 0.42, 0.75);
      vec3 sakura = vec3(1.00, 0.78, 0.91);
      vec3 whiteHot = vec3(1.00, 0.96, 0.99);

      vec3 col = mix(deepPink, transPink, 0.55);
      float boost = 0.16;
      if (vZone > 3.5) {
        col = mix(transPink, sakura, 0.58);
        boost = 0.44;
      } else if (vZone > 2.5) {
        col = mix(sakura, whiteHot, 0.52);
        boost = 0.32;
      } else if (vZone > 1.5) {
        col = mix(transPink, sakura, 0.42);
        boost = 0.20;
      }

      col = mix(col, whiteHot, clamp(core * 0.36 + vScan * 0.58 + vStream * 0.25, 0.0, 0.86));
      float alpha = shape * vAlpha * boost * (0.62 + vScan * 0.95 + vStream * 0.85) * (0.88 + uTransAm * 0.42) * uFocusDim;
      alpha = clamp(alpha, 0.0, 0.86);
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
    uniform vec2 uDir; // texelStep * axis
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
      // Gentle filmic shoulder keeps stars crisp and pink cores velvety without harsh clipping
      vec3 mapped = mix(combined, acesFilm(combined * 1.12), 0.42);
      gl_FragColor = vec4(clamp(mapped, 0.0, 1.0), 1.0);
    }
  `;

  // ---------------------------------------------------------------------------
  // Compile Programs & Cache Locations
  // ---------------------------------------------------------------------------
  const cosmosProg = createProgram(QUAD_VS, COSMOS_FS);
  const starProg = createProgram(STAR_VS, STAR_FS);
  const reliefProg = createProgram(RELIEF_VS, RELIEF_FS);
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
  // Realistic blackbody stellar chromaticities (O/B blue-white, A/F pure white, G/K warm cream, rare rose dust star)
  const starPalette = [
    [0.74, 0.86, 1.00], // O/B blue-white
    [0.90, 0.94, 1.00], // A blue-silver
    [1.00, 0.99, 0.98], // F pure starlight
    [1.00, 0.94, 0.86], // G warm white
    [1.00, 0.84, 0.72], // K amber-gold
    [1.00, 0.78, 0.90], // subtle H-alpha rose star
  ];
  for (let i = 0; i < STAR_COUNT; i++) {
    const o = i * 9;
    // Concentrate a subtle ~32% along the diagonal Milky Way band for cohesive depth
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

    const mag = Math.pow(randStar(), 3.6); // Power-law magnitude distribution (many faint, few brilliant)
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
  // Offscreen FBOs for Multi-Pass Soft Bloom
  // ---------------------------------------------------------------------------
  let useBloom = true;
  let sceneFbo = null;
  let bloomFboA = null;
  let bloomFboB = null;

  function createRenderTarget(w, h) {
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
    const complete = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (!complete) {
      gl.deleteFramebuffer(fbo);
      gl.deleteTexture(tex);
      return null;
    }
    return { fbo, tex, w, h };
  }

  function destroyTarget(t) {
    if (!t) return;
    gl.deleteFramebuffer(t.fbo);
    gl.deleteTexture(t.tex);
  }

  function rebuildFbos(w, h) {
    destroyTarget(sceneFbo);
    destroyTarget(bloomFboA);
    destroyTarget(bloomFboB);
    const bw = Math.max(64, Math.floor(w / 4));
    const bh = Math.max(64, Math.floor(h / 4));
    sceneFbo = createRenderTarget(w, h);
    bloomFboA = createRenderTarget(bw, bh);
    bloomFboB = createRenderTarget(bw, bh);
    useBloom = Boolean(sceneFbo && bloomFboA && bloomFboB);
  }

  // ---------------------------------------------------------------------------
  // Textures & GN-0000 3D Relief Mesh + Binary Point/Line Buffers
  // ---------------------------------------------------------------------------
  let cosmosTex = null;
  let cosmosReady = false;
  let cosmosSize = [1344, 756];

  let holoTex = null;
  let holoTexReady = false;
  let reliefVbo = null;
  let reliefIbo = null;
  let reliefIndexCount = 0;

  let lineBuffer = null;
  let pointBuffer = null;
  let lineVertexCount = 0;
  let pointCount = 0;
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
    img.onerror = () => {
      // Graceful fallback if optional texture unavailable
    };
    img.src = url;
  }

  function buildReliefMeshFromImage(img) {
    // Read back the smooth 3D anatomical depth map encoded in gn0000-holo.png Alpha channel
    const sampleW = 192;
    const sampleH = 256;
    const off = document.createElement("canvas");
    off.width = sampleW;
    off.height = sampleH;
    const ctx = off.getContext("2d", { willReadFrequently: true });
    let alphaPixels = null;
    if (ctx) {
      ctx.drawImage(img, 0, 0, sampleW, sampleH);
      alphaPixels = ctx.getImageData(0, 0, sampleW, sampleH).data;
    }

    const cols = 72;
    const rows = 96;
    const aspect = img.naturalWidth / Math.max(1, img.naturalHeight); // 0.75
    const verts = new Float32Array((cols + 1) * (rows + 1) * 6); // x, y, z, u, v, depth
    let ptr = 0;

    for (let r = 0; r <= rows; r++) {
      const v = r / rows;
      const y = (0.5 - v) * 2.0;
      const sy = Math.min(sampleH - 1, Math.round(v * (sampleH - 1)));
      for (let c = 0; c <= cols; c++) {
        const u = c / cols;
        const x = (u - 0.5) * 2.0 * aspect;
        const sx = Math.min(sampleW - 1, Math.round(u * (sampleW - 1)));
        const d = alphaPixels ? alphaPixels[(sy * sampleW + sx) * 4 + 3] / 255.0 : 0.45;
        const z = (d - 0.45) * 0.46;
        verts[ptr++] = x;
        verts[ptr++] = y;
        verts[ptr++] = z;
        verts[ptr++] = u;
        verts[ptr++] = v;
        verts[ptr++] = d;
      }
    }

    const indices = new Uint16Array(cols * rows * 6);
    let idx = 0;
    const stride = cols + 1;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const a = r * stride + c;
        const b = a + 1;
        const d = a + stride;
        const e = d + 1;
        indices[idx++] = a; indices[idx++] = d; indices[idx++] = b;
        indices[idx++] = b; indices[idx++] = d; indices[idx++] = e;
      }
    }

    reliefVbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, reliefVbo);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);

    reliefIbo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, reliefIbo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    reliefIndexCount = indices.length;
  }

  async function loadBinaryModel() {
    try {
      const response = await fetch("/assets/gn0000-holo.bin");
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const buf = await response.arrayBuffer();
      const view = new DataView(buf);
      const magic = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
      if (magic !== "GN00") throw new Error("Invalid GN00 binary header");

      lineVertexCount = view.getUint32(8, true);
      pointCount = view.getUint32(12, true);
      const sx = view.getFloat32(16, true) / 32767.0;
      const sy = view.getFloat32(20, true) / 32767.0;
      const sz = view.getFloat32(24, true) / 32767.0;

      let offset = 32;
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

      binReady = true;
      if (!moving) renderOnce();
    } catch (err) {
      console.warn("Could not load GN-0000 particle binary:", err);
    }
  }

  // ---------------------------------------------------------------------------
  // Dual-View Automatic Camera Presets (Zero Redundant UI Toggle Buttons!)
  //   - Veda (#veda): Heroic 3/4 upper-body close-up showcasing face, eyes, V-fins,
  //     chest GN condenser & Twin GN Drives behind the centered glass workspace
  //   - Translation (default): Full-body levitating projection with complete hands
  //     and armored legs suspended in the Milky Way galaxy
  // ---------------------------------------------------------------------------
  const PRESETS = {
    bust: {
      dist: 2.08,
      targetX: -0.04,
      targetY: 0.34,
      targetZ: 0.0,
      baseYaw: 0.02,
      pitch: 0.02,
      fovDeg: 38,
      viewScale: 1.0,
      cosmosZoom: 0.65,
    },
    full: {
      dist: 3.16,
      targetX: 0.0,
      targetY: -0.02,
      targetZ: 0.0,
      baseYaw: 0.0,
      pitch: 0.01,
      fovDeg: 39,
      viewScale: 0.92,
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
  let simTime = 1.85; // Start with holographic scanner lighting the upper torso & face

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
    const smooth = 1.0 - Math.exp(-dt * 3.4);
    const fastSmooth = 1.0 - Math.exp(-dt * 5.8);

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

    // Gentle restrained 3D stereoscopic parallax sway (±11°–15°) so relief stays sharp & volumetric
    const swayAmp = viewMode === "bust" ? 0.14 : 0.19;
    const swayYaw = Math.sin(simTime * 0.36) * swayAmp + cam.tabImpulse * 0.18;
    const targetYaw = preset.baseYaw + swayYaw + pointerX * 0.14;
    const targetPitch = preset.pitch - pointerY * 0.065 + Math.sin(simTime * 0.44) * 0.022;
    const targetDist = preset.dist + cam.tabImpulse * 0.22;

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
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.clearColor(0.012, 0.008, 0.024, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);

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

    // Enable pure additive luminous blending for stars, hologram relief, scanner lines & GN particles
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

    // Build 3D Hologram Camera Matrix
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

    // Periodic pink laser scanner sweeping down/up the 00 Gundam silhouette
    const scanSpeed = 0.21 + transAmLevel * 0.14;
    const scanPhase = (simTime * scanSpeed) % 1.0;
    const scanY = 1.18 - scanPhase * 2.38;
    const floatY = Math.sin(simTime * 0.92) * 0.022;

    // 3. 3D Displaced Relief GN-0000 Hollow Wireframe Hologram Shell
    if (holoTexReady && reliefVbo && reliefIbo) {
      gl.useProgram(reliefProg);
      gl.bindBuffer(gl.ARRAY_BUFFER, reliefVbo);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, reliefIbo);
      const rPos = gl.getAttribLocation(reliefProg, "aPos");
      const rUv = gl.getAttribLocation(reliefProg, "aUv");
      const rDep = gl.getAttribLocation(reliefProg, "aDepth");
      gl.enableVertexAttribArray(rPos);
      gl.vertexAttribPointer(rPos, 3, gl.FLOAT, false, 24, 0);
      gl.enableVertexAttribArray(rUv);
      gl.vertexAttribPointer(rUv, 2, gl.FLOAT, false, 24, 12);
      gl.enableVertexAttribArray(rDep);
      gl.vertexAttribPointer(rDep, 1, gl.FLOAT, false, 24, 20);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, holoTex);
      gl.uniform1i(gl.getUniformLocation(reliefProg, "uHoloTex"), 0);
      gl.uniformMatrix4fv(gl.getUniformLocation(reliefProg, "uMVP"), false, mvpMat);
      gl.uniform1f(gl.getUniformLocation(reliefProg, "uTime"), simTime);
      gl.uniform1f(gl.getUniformLocation(reliefProg, "uFloatY"), floatY);
      gl.uniform1f(gl.getUniformLocation(reliefProg, "uScanY"), scanY);
      gl.uniform1f(gl.getUniformLocation(reliefProg, "uTransAm"), transAmLevel);
      gl.uniform1f(gl.getUniformLocation(reliefProg, "uFocusDim"), focusDim);
      gl.uniform2f(gl.getUniformLocation(reliefProg, "uParallax"), pointerX + Math.sin(simTime * 0.36) * 0.35, pointerY);

      gl.drawElements(gl.TRIANGLES, reliefIndexCount, gl.UNSIGNED_SHORT, 0);
      gl.disableVertexAttribArray(rPos);
      gl.disableVertexAttribArray(rUv);
      gl.disableVertexAttribArray(rDep);
    }

    // 4. Crisp 3D Laser-Scanner Edge Highlight Segments (9,200 verts)
    if (binReady && lineBuffer && lineVertexCount > 0) {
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
      gl.uniform1f(gl.getUniformLocation(lineProg, "uTime"), simTime);
      gl.uniform1f(gl.getUniformLocation(lineProg, "uScanY"), scanY);
      gl.uniform1f(gl.getUniformLocation(lineProg, "uFloatY"), floatY);
      gl.uniform1f(gl.getUniformLocation(lineProg, "uTransAm"), transAmLevel);
      gl.uniform1f(gl.getUniformLocation(lineProg, "uFocusDim"), focusDim);
      gl.drawArrays(gl.LINES, 0, lineVertexCount);
      gl.disableVertexAttribArray(lPos);
      gl.disableVertexAttribArray(lZone);
      gl.disableVertexAttribArray(lWeight);
    }

    // 5. 38,000 Living 3D Hologram Surface Particles & Twin GN Drive Streams
    if (binReady && pointBuffer && pointCount > 0) {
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

    // Pass 1: Render full scene into offscreen Scene FBO
    gl.bindFramebuffer(gl.FRAMEBUFFER, sceneFbo.fbo);
    renderSceneContent(sceneFbo.w, sceneFbo.h);

    // Pass 2: Extract luminous highlights into 1/4-res bloomFboA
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
    gl.uniform1f(gl.getUniformLocation(compositeProg, "uBloomStrength"), 0.24 + transAmLevel * 0.18);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  function renderOnce() {
    stepSimulation(0.016);
    drawFrame();
  }

  function tick(now) {
    rafId = null;
    if (!moving || document.hidden) return;

    // Throttle to ~26 fps during local ASR / Ollama inference to keep audio & LLM blazing fast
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
    pointerTargetX = (event.clientX / Math.max(1, window.innerWidth) - 0.5) * 2.0;
    pointerTargetY = (event.clientY / Math.max(1, window.innerHeight) - 0.5) * 2.0;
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

  loadImageTexture("/assets/gn0000-holo.png", (tex, img) => {
    holoTex = tex;
    buildReliefMeshFromImage(img);
    holoTexReady = true;
    if (!moving) renderOnce();
  });

  loadBinaryModel();

  // Deterministic inspection hook for automated visual QA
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
        cam.yaw = p.baseYaw;
        cam.pitch = p.pitch;
        cam.fovDeg = p.fovDeg;
        cam.viewScale = p.viewScale;
        cam.cosmosZoom = p.cosmosZoom;
        cam.tabImpulse = 0;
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
        ready: cosmosReady && holoTexReady && binReady,
        cosmosReady,
        holoTexReady,
        binReady,
        useBloom,
        isWebGL2,
        viewMode,
        lineVertices: lineVertexCount,
        points: pointCount,
        stars: STAR_COUNT,
        transAmLevel,
        inferenceBusy,
        moving,
      };
    },
  };
})();
