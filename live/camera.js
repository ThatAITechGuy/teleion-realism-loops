// One virtual camera for renders and reference panoramas, so both are judged the same way.
import * as THREE from 'three';

const quad = 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }';

const glowShader = `
uniform sampler2D tColor; uniform vec2 px; varying vec2 vUv;
void main(){
  vec3 s = vec3(0.0); float w = 0.0;
  for (int i = 0; i < 40; i++) {
    float f = (float(i) + 0.5) / 40.0, a = float(i) * 2.399963;
    float g = exp(-3.0 * f);
    s += min(texture2D(tColor, vUv + vec2(cos(a), sin(a)) * sqrt(f) * px).rgb, vec3(12.0)) * g; w += g;
  }
  gl_FragColor = vec4(s / w, 1.0);
}`;

const finishShader = `
#include <packing>
uniform sampler2D tColor, tGlow, tDepth;
uniform float near, far, exposure, contact, glow, contrast, saturation, vignette, grain, aspect, tanHalf, hasDepth;
varying vec2 vUv;
float dist(vec2 uv){ return -perspectiveDepthToViewZ(texture2D(tDepth, uv).x, near, far); }
float hash(vec2 p){ vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
vec3 viewPos(vec2 uv){ float d = dist(uv); return vec3((uv * 2.0 - 1.0) * vec2(aspect, 1.0) * tanHalf * d, -d); }
float occlusion(){
  float d0 = dist(vUv); if (d0 > far * 0.9) return 1.0;
  vec3 p = viewPos(vUv), n = normalize(cross(dFdx(p), dFdy(p)));
  float turn = hash(floor(vUv * vec2(1280.0 * aspect / 1.7778, 720.0))) * 6.2832, sum = 0.0;
  for (int i = 0; i < 20; i++) {
    float f = (float(i) + 0.5) / 20.0, a = float(i) * 2.399963 + turn;
    vec2 o = vec2(cos(a), sin(a)) * sqrt(f) * 0.45 / (tanHalf * d0) * 0.5;
    vec3 v = viewPos(vUv + o * vec2(1.0 / aspect, 1.0)) - p; float l2 = dot(v, v);
    sum += max(0.0, dot(v, n) - 0.015 * d0 * 0.2) / (l2 + 0.02) * smoothstep(0.7, 0.2, sqrt(l2));
  }
  return clamp(1.0 - contact * sum / 20.0 * 1.3, 0.0, 1.0);
}
void main(){
  vec3 c = texture2D(tColor, vUv).rgb;
  if (hasDepth > 0.5) c *= occlusion();
  c = mix(c, texture2D(tGlow, vUv).rgb, glow);
  gl_FragColor = vec4(c * exposure, 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
  vec3 k = clamp(gl_FragColor.rgb, 0.0, 1.0);
  float y = dot(k, vec3(0.2126, 0.7152, 0.0722));
  k = mix(vec3(y), k, saturation);
  k = mix(k, k * k * (3.0 - 2.0 * k), contrast);
  vec2 q = (vUv - 0.5) * vec2(aspect / 1.7778, 1.0);
  k *= 1.0 - vignette * smoothstep(0.1, 0.55, dot(q, q));
  k += (hash(gl_FragCoord.xy + 17.0) - 0.5) * grain;
  gl_FragColor = vec4(k, 1.0);
}`;

export const plainLook = { exposure: 1, contact: 0, glow: 0, contrast: 0, saturation: 1, vignette: 0, grain: 0 };

export class PhotoCamera {
  constructor(canvas) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(1);
    this.renderer.toneMapping = THREE.AgXToneMapping;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.targets = new Map();
    this.screen = new THREE.Scene();
    this.flat = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.mesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2));
    this.mesh.frustumCulled = false;
    this.screen.add(this.mesh);
    this.glow = new THREE.ShaderMaterial({ vertexShader: quad, fragmentShader: glowShader, depthTest: false, depthWrite: false, uniforms: { tColor: { value: null }, px: { value: new THREE.Vector2() } } });
    const names = ['tColor', 'tGlow', 'tDepth', 'near', 'far', 'exposure', 'contact', 'glow', 'contrast', 'saturation', 'vignette', 'grain', 'aspect', 'tanHalf', 'hasDepth'];
    this.finish = new THREE.ShaderMaterial({ vertexShader: quad, fragmentShader: finishShader, depthTest: false, depthWrite: false, uniforms: Object.fromEntries(names.map((n) => [n, { value: null }])) });
  }
  target(w, h) {
    const key = `${w}x${h}`;
    if (!this.targets.has(key)) {
      const main = new THREE.WebGLRenderTarget(w, h, { type: THREE.HalfFloatType, samples: 4, depthTexture: new THREE.DepthTexture(w, h) });
      const small = new THREE.WebGLRenderTarget(Math.ceil(w / 4), Math.ceil(h / 4), { type: THREE.HalfFloatType });
      this.targets.set(key, { main, small });
    }
    return this.targets.get(key);
  }
  /** Take a picture. Returns RGBA bytes when read is true. */
  shoot(scene, camera, look, w, h, { read = false, depth = true } = {}) {
    const r = this.renderer, t = this.target(w, h), v = { ...plainLook, ...look };
    r.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    r.setRenderTarget(t.main);
    r.render(scene, camera);
    this.glow.uniforms.tColor.value = t.main.texture;
    this.glow.uniforms.px.value.set(0.05 * (h / w), 0.05);
    this.mesh.material = this.glow;
    r.setRenderTarget(t.small);
    r.render(this.screen, this.flat);
    const u = this.finish.uniforms;
    for (const k of Object.keys(plainLook)) u[k].value = v[k];
    u.tColor.value = t.main.texture; u.tGlow.value = t.small.texture; u.tDepth.value = t.main.depthTexture;
    u.near.value = camera.near; u.far.value = camera.far; u.aspect.value = w / h; u.hasDepth.value = depth ? 1 : 0;
    u.tanHalf.value = Math.tan((camera.fov * Math.PI) / 360);
    this.mesh.material = this.finish;
    r.setRenderTarget(null);
    r.render(this.screen, this.flat);
    if (!read) return null;
    const px = new Uint8Array(w * h * 4), gl = r.getContext();
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
    return px;
  }
}
