#pragma once

// GLSL sources for the renderer. All lighting happens in linear HDR; the composite pass tonemaps.

namespace nbody::shaders {

inline const char* kNoise = R"(
float hash13(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.zyx + 31.32);
    return fract((p.x + p.y) * p.z);
}
float vnoise(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash13(i + vec3(0,0,0)), hash13(i + vec3(1,0,0)), f.x),
                   mix(hash13(i + vec3(0,1,0)), hash13(i + vec3(1,1,0)), f.x), f.y),
               mix(mix(hash13(i + vec3(0,0,1)), hash13(i + vec3(1,0,1)), f.x),
                   mix(hash13(i + vec3(0,1,1)), hash13(i + vec3(1,1,1)), f.x), f.y), f.z);
}
float fbm(vec3 p) {
    float a = 0.5, s = 0.0;
    for (int i = 0; i < 5; ++i) { s += a * vnoise(p); p = p * 2.03 + vec3(1.7, 9.2, 4.1); a *= 0.5; }
    return s;
}
// Procedural galactic background (nebula band + dust), shared by the sky pass and the lens.
vec3 skyColor(vec3 d) {
    vec3 gN = normalize(vec3(0.25, 0.9, -0.35)); // galactic pole
    float lat = dot(d, gN);
    float band = exp(-lat * lat / 0.045);
    float n = fbm(d * 3.0);
    float n2 = fbm(d * 7.0 + vec3(4.0));
    float dust = smoothstep(0.45, 0.7, fbm(d * 5.0 + vec3(9.0)));
    vec3 c = vec3(0.002, 0.003, 0.007);
    c += band * (0.010 + 0.035 * n2 * n2) * mix(vec3(0.45, 0.5, 0.85), vec3(1.0, 0.78, 0.6), n) * (1.0 - 0.8 * dust);
    c += vec3(0.35, 0.10, 0.45) * pow(n, 5.0) * 0.08;
    c += vec3(0.05, 0.25, 0.4) * pow(n2, 6.0) * 0.10;
    return c;
}
// Blackbody colour (Tanner Helland fit), linear RGB.
vec3 blackbody(float K) {
    float t = clamp(K, 1000.0, 40000.0) / 100.0;
    float r = t <= 66.0 ? 255.0 : 329.698727446 * pow(t - 60.0, -0.1332047592);
    float g = t <= 66.0 ? 99.4708025861 * log(t) - 161.1195681661 : 288.1221695283 * pow(t - 60.0, -0.0755148492);
    float b = t >= 66.0 ? 255.0 : (t <= 19.0 ? 0.0 : 138.5177312231 * log(t - 10.0) - 305.0447927307);
    vec3 c = clamp(vec3(r, g, b) / 255.0, 0.0, 1.0);
    return c * c;
}
)";

inline const char* kBodyVS = R"(#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNrm;
layout(location=2) in vec4 iPosRadius;
layout(location=3) in vec4 iColorKind;
layout(location=4) in vec4 iExtra; // seed, spin, emissive, -
uniform mat4 uVP;
out vec3 vNrm;
out vec3 vObj;
out vec3 vWorld;
out vec3 vColor;
flat out float vKind;
flat out vec3 vExtra;
void main() {
    float r = iPosRadius.w;
    vec3 world = iPosRadius.xyz + aPos * r;
    float c = cos(iExtra.y), s = sin(iExtra.y);
    vObj = vec3(c * aNrm.x - s * aNrm.z, aNrm.y, s * aNrm.x + c * aNrm.z);
    vWorld = world;
    vNrm = aNrm;
    vColor = iColorKind.rgb;
    vKind = iColorKind.a;
    vExtra = iExtra.xyz;
    gl_Position = uVP * vec4(world, 1.0);
}
)";

inline const char* kBodyFS = R"(
in vec3 vNrm;
in vec3 vObj;
in vec3 vWorld;
in vec3 vColor;
flat in float vKind;
flat in vec3 vExtra;
uniform vec3 uEye;
uniform float uTime;
uniform int uLightCount;
uniform vec3 uLightPos[8];
uniform vec3 uLightCol[8];
out vec4 frag;

vec3 lightAt(vec3 n, vec3 V, vec3 albedo, float specK, float shininess, vec3 atm, out float lit) {
    vec3 acc = vec3(0.0);
    lit = 0.0;
    for (int i = 0; i < uLightCount; ++i) {
        vec3 Ld = uLightPos[i] - vWorld;
        float d2 = dot(Ld, Ld);
        vec3 L = Ld * inversesqrt(d2);
        vec3 irr = uLightCol[i] / (d2 + 1.0);
        float ndl = dot(n, L);
        float diff = max(ndl, 0.0);
        vec3 H = normalize(L + V);
        float spec = pow(max(dot(n, H), 0.0), shininess) * specK * step(0.0, ndl);
        // Atmospheric scattering approximation: Fresnel rim, wrapping slightly past the terminator.
        float rim = pow(1.0 - max(dot(n, V), 0.0), 2.5) * smoothstep(-0.25, 0.4, ndl);
        acc += irr * (albedo * diff + vec3(spec) + atm * rim * 0.9);
        lit += diff * dot(irr, vec3(0.333));
    }
    return acc;
}

void main() {
    vec3 n = normalize(vNrm);
    vec3 V = normalize(uEye - vWorld);
    vec3 o = normalize(vObj);
    float seed = vExtra.x;
    vec3 col;
    if (vKind > 2.5) {
        // Debris: dark cratered rock.
        float h = fbm(o * 5.0 + seed * 13.0);
        vec3 albedo = vColor * (0.45 + 0.9 * h);
        float lit;
        col = lightAt(n, V, albedo, 0.05, 16.0, vec3(0.0), lit) + albedo * 0.03;
    } else if (vKind > 1.5) {
        // Black hole: perfect absorber with a faint photon-sphere rim.
        float rim = pow(1.0 - max(dot(n, V), 0.0), 6.0);
        col = vec3(1.0, 0.55, 0.25) * rim * 0.6;
    } else if (vKind > 0.5) {
        // Star: emissive, linear limb darkening I(mu) = 1 - u (1 - mu) with u = 0.6, plus granulation.
        float mu = max(dot(n, V), 0.0);
        float limb = 1.0 - 0.6 * (1.0 - mu);
        float gran = 0.82 + 0.36 * fbm(o * 14.0 + vec3(uTime * 0.25, seed * 7.0, -uTime * 0.18));
        float spots = smoothstep(0.62, 0.7, fbm(o * 4.0 + seed * 3.0 + uTime * 0.02));
        col = vColor * vExtra.z * limb * gran * (1.0 - 0.45 * spots);
        col += vec3(1.0, 0.9, 0.75) * pow(mu, 8.0) * vExtra.z * 0.15;
    } else {
        // Planet: gas giant bands or rocky continents, oceans, clouds and ice caps.
        bool gas = vExtra.z > 0.5;
        vec3 albedo;
        float specK = 0.0;
        if (gas) {
            float turb = fbm(o * vec3(2.0, 6.0, 2.0) + seed * 5.0 + vec3(uTime * 0.01, 0.0, 0.0));
            float bands = sin(o.y * (14.0 + seed * 10.0) + turb * 3.5);
            albedo = mix(vColor * 0.62, min(vColor * 1.25 + 0.05, vec3(1.0)), bands * 0.5 + 0.5);
            albedo *= 0.85 + 0.3 * fbm(o * 9.0 + seed);
            float storm = 1.0 - smoothstep(0.0, 0.12, length(o - normalize(vec3(0.6, -0.25, 0.75))));
            albedo = mix(albedo, vec3(0.75, 0.35, 0.2), storm * 0.8);
        } else {
            float h = fbm(o * 2.4 + seed * 7.0);
            vec3 ocean = vColor * 0.45;
            vec3 land = mix(vec3(0.34, 0.33, 0.22), vColor * 0.8 + vec3(0.1, 0.12, 0.0), 0.35);
            land *= 0.75 + 0.5 * fbm(o * 9.0 + seed);
            float isLand = smoothstep(0.49, 0.53, h);
            albedo = mix(ocean, land, isLand);
            specK = (1.0 - isLand) * 0.35;
            float ice = smoothstep(0.78, 0.86, abs(o.y) + 0.08 * h);
            albedo = mix(albedo, vec3(0.92, 0.95, 1.0), ice);
            float clouds = smoothstep(0.52, 0.72, fbm(o * 3.5 + vec3(uTime * 0.03, seed, 0.0)));
            albedo = mix(albedo, vec3(0.95), clouds * 0.7);
            specK *= 1.0 - clouds;
        }
        vec3 atm = gas ? vColor * 0.35 : mix(vec3(0.35, 0.6, 1.0), vColor, 0.3) * 0.7;
        float lit;
        col = lightAt(n, V, albedo, specK, 48.0, atm, lit);
        col += albedo * 0.018 + atm * pow(1.0 - max(dot(n, V), 0.0), 3.0) * 0.04;
    }
    frag = vec4(col, 1.0);
}
)";

inline const char* kLineVS = R"(#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec4 aCol;
uniform mat4 uVP;
out vec4 vCol;
void main() {
    vCol = aCol;
    gl_Position = uVP * vec4(aPos, 1.0);
}
)";

inline const char* kLineFS = R"(#version 330 core
in vec4 vCol;
out vec4 frag;
void main() { frag = vCol; }
)";

inline const char* kGlowVS = R"(#version 330 core
layout(location=0) in vec3 aPos;
layout(location=2) in vec4 iPosSize;
layout(location=3) in vec4 iColor;
uniform mat4 uView;
uniform mat4 uProj;
out vec2 vUv;
out vec4 vColor;
void main() {
    vec4 vp = uView * vec4(iPosSize.xyz, 1.0);
    vp.xy += aPos.xy * iPosSize.w;
    vUv = aPos.xy;
    vColor = iColor;
    gl_Position = uProj * vp;
}
)";

inline const char* kGlowFS = R"(#version 330 core
in vec2 vUv;
in vec4 vColor;
out vec4 frag;
void main() {
    float r2 = dot(vUv, vUv);
    if (r2 > 1.0) discard;
    // a = 0: soft glow (core + long halo); a = 1: compact spark.
    float halo = 1.0 / (1.0 + r2 * 28.0) - 1.0 / 29.0;
    float core = exp(-r2 * 18.0);
    float spark = exp(-r2 * 6.0);
    float f = mix(halo * 0.9 + core * 0.6, spark, vColor.a);
    float edge = 1.0 - smoothstep(0.7, 1.0, r2);
    frag = vec4(vColor.rgb * f * edge, 1.0);
}
)";

inline const char* kDiskVS = R"(#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNrm;  // x = radial parameter, y = angle fraction
layout(location=2) in vec4 iPosInner;
layout(location=3) in vec4 iParams; // outer radius, beta scale, seed, intensity
uniform mat4 uVP;
out vec3 vWorld;
out float vX;      // r / r_in
out float vU;
out vec3 vTangent;
out float vPhi;
flat out vec4 vParams;
void main() {
    float rin = iPosInner.w;
    float rout = iParams.x;
    float u = aNrm.x;
    float r = mix(rin, rout, u * u);   // more resolution near the hot inner edge
    vec3 world = iPosInner.xyz + aPos * r;
    vWorld = world;
    vX = r / rin;
    vU = u;
    vTangent = vec3(aPos.z, 0.0, -aPos.x); // prograde: counter-clockwise about +y
    vPhi = aNrm.y * 6.2831853;
    vParams = iParams;
    gl_Position = uVP * vec4(world, 1.0);
}
)";

inline const char* kDiskFS = R"(
in vec3 vWorld;
in float vX;
in float vU;
in vec3 vTangent;
in float vPhi;
flat in vec4 vParams;
uniform vec3 uEye;
uniform float uTime;
out vec4 frag;
void main() {
    float x = max(vX, 1.0001);
    // Shakura–Sunyaev thin-disk temperature: T ∝ r^(-3/4) (1 − sqrt(r_in / r))^(1/4), peak ≈ 0.488 at r = 49/36 r_in.
    float f = pow(x, -0.75) * pow(max(1.0 - sqrt(1.0 / x), 0.0), 0.25) / 0.488;
    // Keplerian speed with r_in = 3 r_s (ISCO): v/c = sqrt(r_s / 2r) = sqrt(1 / (6x)).
    float beta = clamp(sqrt(1.0 / (6.0 * x)) * vParams.y, 0.0, 0.95);
    float gamma = inversesqrt(1.0 - beta * beta);
    vec3 toEye = normalize(uEye - vWorld);
    float cosT = dot(normalize(vTangent), toEye);
    float doppler = 1.0 / (gamma * (1.0 - beta * cosT));
    float gravShift = sqrt(max(1.0 - 1.0 / (3.0 * x), 0.0)); // g = sqrt(1 − r_s / r)
    float D = doppler * gravShift;
    float T = 5200.0 * f * D;
    // Turbulence advected at the local Keplerian angular velocity ω ∝ r^(-3/2) (flow-map cross-fade).
    float omega = 1.6 * pow(x, -1.5);
    float p1 = fract(uTime * 0.08), p2 = fract(uTime * 0.08 + 0.5);
    float w1 = 1.0 - abs(2.0 * p1 - 1.0);
    float a1 = vPhi - omega * p1 * 12.5, a2 = vPhi - omega * p2 * 12.5;
    float lx = log(x) * 5.0;
    float n1 = fbm(vec3(cos(a1) * 3.0, sin(a1) * 3.0, lx) + vParams.z);
    float n2 = fbm(vec3(cos(a2) * 3.0, sin(a2) * 3.0, lx) + vParams.z);
    float n = mix(n2, n1, w1);
    float streaks = 0.45 + 1.1 * n * n;
    // Bolometric intensity ∝ D^4 · T_emit^4 (softened for display).
    float I = pow(f, 2.6) * pow(D, 4.0) * vParams.w * streaks;
    float edge = smoothstep(1.0, 1.08, x) * (1.0 - smoothstep(0.65, 1.0, vU));
    frag = vec4(blackbody(T) * I * edge, 1.0);
}
)";

inline const char* kSkyVS = R"(#version 330 core
out vec2 vNdc;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    vNdc = p * 2.0 - 1.0;
    gl_Position = vec4(vNdc, 0.0, 1.0);
}
)";

inline const char* kSkyFS = R"(
in vec2 vNdc;
uniform mat4 uInvVP;
uniform float uTime;
out vec4 frag;
void main() {
    vec4 w = uInvVP * vec4(vNdc, 1.0, 1.0);
    vec3 d = normalize(w.xyz / w.w);
    vec3 c = skyColor(d);
    frag = vec4(c, 1.0);
}
)";

inline const char* kStarVS = R"(#version 330 core
layout(location=0) in vec3 aDir;
layout(location=1) in vec4 aColSize;
uniform mat4 uVP; // projection * rotation-only view
uniform float uTime;
uniform float uScale;
out vec3 vCol;
void main() {
    vec4 p = uVP * vec4(aDir, 1.0);
    gl_Position = p.xyww;
    float tw = 0.85 + 0.15 * sin(uTime * (1.5 + fract(aDir.x * 91.7) * 3.0) + aDir.y * 50.0);
    vCol = aColSize.rgb * tw;
    gl_PointSize = aColSize.a * uScale;
}
)";

inline const char* kStarFS = R"(#version 330 core
in vec3 vCol;
out vec4 frag;
void main() {
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(c, c);
    if (r2 > 1.0) discard;
    frag = vec4(vCol * exp(-r2 * 3.0), 1.0);
}
)";

inline const char* kFullscreenVS = R"(#version 330 core
out vec2 vUv;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    vUv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
)";

// 13-tap downsample (Jimenez 2014) with Karis average on the first pass to kill fireflies.
inline const char* kDownFS = R"(#version 330 core
in vec2 vUv;
uniform sampler2D uSrc;
uniform vec2 uTexel;
uniform int uFirst;
out vec4 frag;
vec3 s(vec2 o) { return texture(uSrc, vUv + o * uTexel).rgb; }
float karis(vec3 c) { return 1.0 / (1.0 + dot(c, vec3(0.2126, 0.7152, 0.0722))); }
void main() {
    vec3 a = s(vec2(-2, 2)), b = s(vec2(0, 2)), c = s(vec2(2, 2));
    vec3 d = s(vec2(-2, 0)), e = s(vec2(0, 0)), f = s(vec2(2, 0));
    vec3 g = s(vec2(-2, -2)), h = s(vec2(0, -2)), i = s(vec2(2, -2));
    vec3 j = s(vec2(-1, 1)), k = s(vec2(1, 1)), l = s(vec2(-1, -1)), m = s(vec2(1, -1));
    vec3 o;
    if (uFirst == 1) {
        vec3 g0 = (a + b + d + e) * 0.25, g1 = (b + c + e + f) * 0.25;
        vec3 g2 = (d + e + g + h) * 0.25, g3 = (e + f + h + i) * 0.25, g4 = (j + k + l + m) * 0.25;
        float w0 = karis(g0), w1 = karis(g1), w2 = karis(g2), w3 = karis(g3), w4 = karis(g4);
        o = (g0 * w0 * 0.125 + g1 * w1 * 0.125 + g2 * w2 * 0.125 + g3 * w3 * 0.125 + g4 * w4 * 0.5) /
            (w0 * 0.125 + w1 * 0.125 + w2 * 0.125 + w3 * 0.125 + w4 * 0.5);
    } else {
        o = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
    }
    frag = vec4(max(o, 0.0), 1.0);
}
)";

inline const char* kUpFS = R"(#version 330 core
in vec2 vUv;
uniform sampler2D uSrc;
uniform vec2 uTexel;
uniform float uRadius;
out vec4 frag;
vec3 s(vec2 o) { return texture(uSrc, vUv + o * uTexel * uRadius).rgb; }
void main() {
    vec3 c = s(vec2(0)) * 4.0;
    c += (s(vec2(-1, 0)) + s(vec2(1, 0)) + s(vec2(0, -1)) + s(vec2(0, 1))) * 2.0;
    c += s(vec2(-1, -1)) + s(vec2(1, -1)) + s(vec2(-1, 1)) + s(vec2(1, 1));
    frag = vec4(c / 16.0, 1.0);
}
)";

inline const char* kCompositeFS = R"(
in vec2 vUv;
uniform sampler2D uScene;
uniform sampler2D uDepth;
uniform sampler2D uBloom;
uniform float uExposure;
uniform float uBloomStrength;
uniform float uAspect;
uniform float uNear, uFar;
uniform float uTime;
uniform int uHoleCount;
uniform vec4 uHole[8];      // xy = screen uv, z = Einstein radius (uv-y units), w = shadow radius
uniform float uHoleDepth[8]; // linear depth of the hole's front surface
uniform float uHoleRamp[8];  // depth range over which lensing ramps in (thin-lens D_ls / D_s)
uniform mat4 uInvVPRot;      // inverse(projection * rotation-only view), for off-screen sky
uniform int uShowSky;
out vec4 frag;

float linearDepth(float d) {
    float z = d * 2.0 - 1.0;
    return 2.0 * uNear * uFar / (uFar + uNear - z * (uFar - uNear));
}

vec3 aces(vec3 x) {
    // Narkowicz ACES fit.
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec2 uv = vUv;
    float depth = linearDepth(texture(uDepth, vUv).r);
    vec2 offset = vec2(0.0);
    float shadow = 0.0;
    vec3 ring = vec3(0.0);
    for (int i = 0; i < uHoleCount; ++i) {
        // Deflection scales with the source's distance behind the lens (D_ls / D_s), so matter just
        // behind the hole is bent less than the distant sky; foreground is not lensed at all.
        float behind = smoothstep(0.0, 1.0, (depth - uHoleDepth[i]) / uHoleRamp[i]);
        if (behind <= 0.0) continue;
        vec2 d = (vUv - uHole[i].xy) * vec2(uAspect, 1.0);
        float r = max(length(d), 1e-5);
        float tE = uHole[i].z * sqrt(behind);
        // Point-mass thin lens: image at θ shows the source at β = θ − θ_E² / θ.
        offset += d / r * (tE * tE / r);
        float rs = uHole[i].w;
        shadow = max(shadow, 1.0 - smoothstep(rs * 0.97, rs * 1.03, r));
        float pr = exp(-pow((r - rs * 1.04) / (rs * 0.03 + 1e-4), 2.0));
        ring += vec3(1.0, 0.7, 0.45) * pr * 0.35;
    }
    uv -= offset / vec2(uAspect, 1.0);
    vec3 col;
    // Lensed rays that leave the frame: blend to the procedural sky in that direction.
    vec2 outside = max(max(-uv, uv - 1.0), 0.0);
    float inFrame = 1.0 - smoothstep(0.0, 0.03, max(outside.x, outside.y));
    col = texture(uScene, clamp(uv, 0.0, 1.0)).rgb;
    if (inFrame < 1.0) {
        vec4 w = uInvVPRot * vec4(uv * 2.0 - 1.0, 1.0, 1.0);
        vec3 sky = uShowSky == 1 ? skyColor(normalize(w.xyz / w.w)) : vec3(0.0);
        col = mix(sky, col, inFrame);
    }
    col = col * (1.0 - shadow) + ring * (1.0 - shadow);
    col += texture(uBloom, vUv).rgb * uBloomStrength;
    col *= uExposure;
    col = aces(col);
    // Vignette + gamma + triangular dither to avoid banding in the dark sky.
    vec2 q = vUv - 0.5;
    col *= 1.0 - dot(q, q) * 0.45;
    col = pow(col, vec3(1.0 / 2.2));
    float n = fract(sin(dot(gl_FragCoord.xy + uTime, vec2(12.9898, 78.233))) * 43758.5453);
    col += (n - 0.5) / 255.0;
    frag = vec4(col, 1.0);
}
)";

} // namespace nbody::shaders
