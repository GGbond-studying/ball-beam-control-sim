import json
import os

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results")

_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>摆杆-钢球 控制仿真面板</title>
<style>
  body { margin:0; font-family:"Segoe UI", "Microsoft YaHei", sans-serif; background:#12151c; color:#e8eaf0; }
  .wrap { display:flex; height:100vh; }
  .side { width:290px; padding:14px; background:#1b2029; overflow-y:auto; box-sizing:border-box; }
  .side h1 { font-size:16px; margin:0 0 10px; color:#7dd3fc; }
  .side h2 { font-size:12px; margin:14px 0 4px; color:#94a3b8; text-transform:uppercase; letter-spacing:.5px; }
  .ctl { margin:6px 0; }
  .ctl label { display:flex; justify-content:space-between; font-size:12px; color:#cbd5e1; }
  .ctl input[type=range] { width:100%; accent-color:#38bdf8; }
  select, button { width:100%; padding:6px; background:#263041; color:#e8eaf0; border:1px solid #3a4a63; border-radius:6px; font-size:13px; }
  button { cursor:pointer; margin-top:6px; }
  button:hover { background:#31435f; }
  .main { flex:1; display:flex; flex-direction:column; }
  #canvas { width:100%; height:100%; display:block; }
  .status { position:absolute; left:310px; top:8px; font-size:12px; color:#94a3b8; background:#1b2029cc; padding:4px 10px; border-radius:6px; }
  .note { font-size:11px; color:#64748b; margin-top:10px; line-height:1.5; }
</style>
</head>
<body>
<div class="wrap">
  <div class="side">
    <h1>摆杆-钢球 控制仿真</h1>
    <div class="ctl">
      <label>算法 <select id="algo">
        <option value="pid">PID（任务3基线）</option>
        <option value="lqi">LQI + 卡尔曼</option>
        <option value="adrc">ADRC (PI-ESO)</option>
      </select></label>
    </div>
    <div class="ctl">
      <label>扰动模式 <select id="disturb">
        <option value="none">静止（无车体扰动）</option>
        <option value="car">整车（梯形加减速）</option>
      </select></label>
    </div>
    <h2>目标位置</h2>
    <div class="ctl"><label>target <span id="targetVal">0.00</span></label>
      <input type="range" id="targetSlider" min="-0.1" max="0.1" step="0.001" value="0"></div>
    <h2>PID 参数</h2>
    <div class="ctl"><label>kp <span id="kpVal">1.20</span></label>
      <input type="range" id="kp" min="0" max="3" step="0.05" value="1.2"></div>
    <div class="ctl"><label>ki <span id="kiVal">0.30</span></label>
      <input type="range" id="ki" min="0" max="1" step="0.05" value="0.3"></div>
    <div class="ctl"><label>kd <span id="kdVal">1.00</span></label>
      <input type="range" id="kd" min="0" max="3" step="0.05" value="1.0"></div>
    <h2>环境</h2>
    <div class="ctl"><label>测量噪声 ±mm <span id="noiseVal">2.0</span></label>
      <input type="range" id="noise" min="0" max="6" step="0.5" value="2"></div>
    <div class="ctl"><label>振动 sigma <span id="vibVal">0.020</span></label>
      <input type="range" id="vib" min="0" max="0.06" step="0.005" value="0.02"></div>
    <div class="ctl"><label>静摩擦 mu_rs <span id="muVal">0.020</span></label>
      <input type="range" id="mu" min="0" max="0.05" step="0.002" value="0.02"></div>
    <div class="ctl"><label>时间倍率 <span id="tsVal">1.0</span></label>
      <input type="range" id="tscale" min="0.2" max="4" step="0.1" value="1"></div>
    <button id="resetBtn">复位</button>
    <div class="note">物理步长 1ms（RK4），控制环 60Hz；JS 复刻 Python 端
      BallBeam + RollingFriction + StepperServo 与控制器（曲柄5cm + 连杆6cm，
      电机在水管右端正下方）。点击摆杆任意位置可设置目标。</div>
  </div>
  <div class="main">
    <div class="status" id="status"></div>
    <canvas id="canvas"></canvas>
  </div>
</div>
<script>
"use strict";
/* ================= 随机数（种子 LCG + Box-Muller） ================= */
function mulberry32(seed){ let a = seed>>>0; return function(){ a|=0; a=a+0x6D2B79F5|0; let t=Math.imul(a^a>>>15,1|a); t=t+Math.imul(t^t>>>7,61|t)^t; return ((t^t>>>14)>>>0)/4294967296; }; }
function makeGauss(seed){ const rnd = mulberry32(seed); return function(){ let u=0,v=0; while(u<=1e-12){u=rnd();} v=rnd(); return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v); }; }
class BandNoise {
  constructor(sigma, fHigh, dt, seed){ this.alpha = 1 - Math.exp(-2*Math.PI*fHigh*dt); this.gain = Math.sqrt(this.alpha/(2-this.alpha)); this.sigma=sigma; this.y=0; this.g = makeGauss(seed); }
  sample(){ this.y += this.alpha*(this.g() - this.y); return this.sigma*this.y/this.gain; }
}

/* ================= 物理参数（与 Python Params 一致） ================= */
const G = 9.81, K_ROLL = 5/7;
const BALL_R = 0.005, BEAM_L = 0.25, STICK_EPS = 1e-6;
const TAU = 0.03, OMEGA_MAX = 200*Math.PI/180, ALPHA_MAX = 6000*Math.PI/180;
const FS = 60, DT = 0.001;
let mu_rs = 0.02, mu_rr = 0.01, v_s = 0.01;

/* ================= 状态 ================= */
let ball, servo, camBuf, z, vib, car, imuBuf, aMeas;
let algo = "pid", disturb = "none";
let params = { target:0, kp:1.2, ki:0.3, kd:1.0, noise:0.002, vib:0.02, tscale:1 };

function clamp(v, lo, hi){ return v < lo ? lo : (v > hi ? hi : v); }

function resetAll(){
  ball = {x:0, v:0};
  servo = {theta:0, omega:0};
  camBuf = [0, 0];           // 1 帧延迟（buffer 首帧为 0）
  z = 0;
  vib = new BandNoise(params.vib, 30, DT, 7);
  aMeas = 0;
  imuBuf = [0, 0];
  car = new CarMotion(11);
  ctrl.reset();
  history = [];
  simT = 0;
}

/* ================= CarMotion（与 Python 一致：梯形剖面 + 加速度平滑） ================= */
class CarMotion {
  constructor(seed){
    const L = 1.5, arc = Math.PI*0.5, total = 2*L + 2*arc;
    const vs = 0.55, vc = 0.35, aacc = 0.8, adec = 1.0;
    const dUp = (vs*vs-vc*vc)/(2*aacc), dDn = (vs*vs-vc*vc)/(2*adec);
    const d0 = vs*vs/(2*aacc), dStop = Math.min(vc*vc/(2*adec), 2*arc-1e-9);
    this.total = total;
    this.zones = [
      [0, d0, "ramp", 0, aacc],
      [d0, L-dDn, "cruise", vs, vs],
      [L-dDn, L, "ramp", vs, -adec],
      [L, L+arc, "cruise", vc, vc],
      [L+arc, L+arc+dUp, "ramp", vc, aacc],
      [L+arc+dUp, 2*L-dDn, "cruise", vs, vs],
      [2*L-dDn, 2*L, "ramp", vs, -adec],
      [2*L, total-dStop, "cruise", vc, vc],
      [total-dStop, total, "ramp", vc, -adec],
    ];
    this.s = 0; this.v = 0; this.aSmooth = 0; this.jerkTau = 0.2;
    this.vib = new BandNoise(0.05, 50, DT, seed);
  }
  zoneAt(s){ for (const z of this.zones){ if (z[0]-1e-12 <= s && s <= z[1]+1e-12) return z; } return this.zones[this.zones.length-1]; }
  accelAt(s){ const z = this.zoneAt(s); return z[2]==="cruise" ? 0 : z[4]; }
  vAt(s){ for (const z of this.zones){ if (z[0]-1e-12 <= s && s <= z[1]+1e-12){
      if (z[2]==="cruise") return z[3];
      return Math.sqrt(Math.max(0, z[3]*z[3] + 2*z[4]*(s-z[0])));
  } } return 0; }
  step(dt){
    let a = 0;
    if (this.s >= this.total - 1e-9){ this.s = this.total; this.v = 0; a = 0; }
    else {
      a = this.accelAt(this.s);
      this.s += this.v*dt + 0.5*a*dt*dt;
      if (this.s >= this.total - 1e-9){ this.s = this.total; this.v = 0; a = 0; }
      else { this.v = this.vAt(this.s); this.aSmooth += (a - this.aSmooth)*Math.min(1, dt/this.jerkTau); }
    }
    return a;
  }
  accelTrue(){ return this.aSmooth + this.vib.sample(); }
}

/* ================= 右侧电机 + 曲柄连杆机构（JS 版，与 Python mechanism_geometry 一致） ================= */
// 水管左端 D 固定铰链；电机在右侧地面，输出轴 A；曲柄 A->B 绕电机轴转，
// 连杆 B->C 连接水管右端 C。零位：曲柄水平向右、连杆竖直、水管水平。
const LINK = (() => {
  const D = [0.02, 0.10], A = [0.22, 0.04];   // 铰链(左端) / 电机轴(右侧地面, 高4cm)
  const r = 0.05, l = 0.06, L = 0.25;         // 曲柄5cm / 连杆6cm / 水管25cm
  let lastB = null;
  const dist2 = (a, b) => (a[0]-b[0])**2 + (a[1]-b[1])**2;
  function solve(theta){
    const C = [D[0] + L*Math.cos(theta), D[1] - L*Math.sin(theta)];
    const dx = C[0]-A[0], dy = C[1]-A[1];
    const d = Math.hypot(dx, dy);
    if (d > r + l + 1e-9 || d < Math.abs(l - r) - 1e-9) return null;   // 几何不可达
    const a = (r*r - l*l + d*d)/(2*d);
    const h = Math.sqrt(Math.max(r*r - a*a, 0));
    const ux = dx/d, uy = dy/d;
    const Px = A[0] + a*ux, Py = A[1] + a*uy;
    const pxn = -uy, pyn = ux;
    const cands = [[Px + h*pxn, Py + h*pyn], [Px - h*pxn, Py - h*pyn]];
    let B;
    if (lastB) B = cands.reduce((best, b) => dist2(b, lastB) < dist2(best, lastB) ? b : best);
    else B = cands.reduce((best, b) => dist2(b, [A[0]+r, A[1]]) < dist2(best, [A[0]+r, A[1]]) ? b : best);  // 初始选"曲柄水平向右"
    lastB = B;
    return { A, B, C, D };
  }
  return { solve, reset(){ lastB = null; } };
})();
// 机构可达角度范围（与动画一致：约 -9° ~ +20°），绘制时对 θ 限位
let thMin = -10*Math.PI/180, thMax = 20*Math.PI/180;
(() => {
  const ok = [];
  for (let deg = -20; deg <= 20.001; deg += 0.25){
    if (LINK.solve(deg*Math.PI/180)) ok.push(deg*Math.PI/180);
  }
  if (ok.length){ thMin = ok[0] + 0.002; thMax = ok[ok.length-1] - 0.002; }
  LINK.reset();
})();


/* ================= 球 + 摆杆动力学（RK4，与 Python ODE 一致） ================= */
function muF(v){ const av = Math.abs(v); if (av < 1e-6) return mu_rs; return mu_rr + (mu_rs-mu_rr)*Math.exp(-(av/v_s)*(av/v_s)); }
function frictionDecel(v, theta){ const n = G*Math.cos(theta); if (Math.abs(v) < 1e-6) return mu_rs*n; return muF(v)*n*Math.sign(v); }

function deriv(s, cmd, aD){
  const theta = s[2];
  const driving = K_ROLL*(G*Math.sin(theta) - aD);
  const brk = K_ROLL*mu_rs*G*Math.cos(theta);
  let aBall;
  if (Math.abs(s[1]) <= STICK_EPS && Math.abs(driving) <= brk) aBall = 0;
  else aBall = driving - K_ROLL*frictionDecel(s[1], theta);
  const kp = 1/(TAU*TAU), kd = 2/TAU;
  const alpha = clamp(kp*(cmd - theta) - kd*s[3], -ALPHA_MAX, ALPHA_MAX);
  return [s[1], aBall, s[3], alpha];
}

function rk4(state, cmd, aD, h){
  const k1 = deriv(state, cmd, aD);
  const s2 = state.map((v,i)=>v + 0.5*h*k1[i]);
  const k2 = deriv(s2, cmd, aD);
  const s3 = state.map((v,i)=>v + 0.5*h*k2[i]);
  const k3 = deriv(s3, cmd, aD);
  const s4 = state.map((v,i)=>v + h*k3[i]);
  const k4 = deriv(s4, cmd, aD);
  return state.map((v,i)=>v + h*(k1[i] + 2*k2[i] + 2*k3[i] + k4[i])/6);
}

/* ================= 摄像头（60Hz + 1 帧延迟 + 噪声 + 量化） ================= */
function cameraSample(xTrue, sigma){
  camBuf.push(xTrue);
  if (camBuf.length > 2) camBuf.shift();
  const y = camBuf[0] + makeGauss(12345)()*sigma;
  return Math.round(y/0.001)*0.001;
}

/* ================= LQI 嵌入常数 ================= */
const AD_MAT = __AD__;
const BD_VEC = __BD__;
const K_LQI = __K__;
const L_OBS = __L__;

/* ================= 控制器 ================= */
const THETA_LIMIT = 10*Math.PI/180;
const ctrl = {
  algo: "pid",
  pid: { integral:0, vel:0, zPrev:0, targetPrev:null, prof:null, profT:0, stickT:0 },
  lqi: { xhat:[0,0,0,0], vf:0, zint:0, ulast:0, zslow:0, stallT:0, nudgeT:0 },
  adrc: { z1:0, z2:0, z3:0, u:0, yf:0, errInt:0, zslow:0, stallT:0, nudgeT:0, tg:null },
  reset(){
    this.pid = { integral:0, vel:0, zPrev:0, targetPrev:null, prof:null, profT:0, stickT:0 };
    this.lqi = { xhat:[0,0,0,0], vf:0, zint:0, ulast:0, zslow:0, stallT:0, nudgeT:0 };
    this.adrc = { z1:0, z2:0, z3:0, u:0, yf:0, errInt:0, zslow:0, stallT:0, nudgeT:0, tg:null };
  },
  trapezoid(x0, x1){
    const s = Math.abs(x1-x0), sign = x1 >= x0 ? 1 : -1;
    const vmax = 0.06, amax = 0.3;
    const ta = vmax/amax, da = 0.5*amax*ta*ta;
    let t1, t2, t3, vp;
    if (s <= 2*da){ t1 = t3 = Math.sqrt(s/amax); t2 = 0; vp = amax*t1; }
    else { t1 = t3 = ta; t2 = (s-2*da)/vmax; vp = vmax; }
    return { x0, x1, sign, amax, t1, t2, t3, vp,
      eval(t){
        if (t < 0) return [this.x0, 0];
        if (t < this.t1) return [this.x0 + sign*0.5*amax*t*t, sign*amax*t];
        if (t < this.t1+this.t2){ const d1 = 0.5*amax*this.t1*this.t1; return [this.x0 + sign*(d1 + vp*(t-this.t1)), sign*vp]; }
        if (t < this.t1+this.t2+this.t3){ const tr = t-this.t1-this.t2; return [this.x1 - sign*0.5*amax*(this.t3-tr)**2, sign*(vp - amax*tr)]; }
        return [this.x1, 0];
      },
      accel(t){ if (t<0 || t>this.t1+this.t2+this.t3) return 0; if (t<this.t1) return sign*amax; if (t<this.t1+this.t2) return 0; return -sign*amax; }
    };
  },
  step(dtC, zz, target, aMeasV){
    const zzC = Math.max(-BEAM_L, Math.min(BEAM_L, zz));
    let u = 0;
    if (this.algo === "pid"){
      const P = this.pid;
      if (target !== P.targetPrev){ P.prof = this.trapezoid(P.zPrev, target); P.profT = 0; P.targetPrev = target; }
      let xRef = target, vRef = 0, aRef = 0;
      if (P.prof){ const ev = P.prof.eval(P.profT); xRef = ev[0]; vRef = ev[1]; aRef = P.prof.accel(P.profT); P.profT += dtC; }
      P.vel = 0.85*P.vel + 0.15*(zzC - P.zPrev)/Math.max(dtC, 1e-9);
      P.zPrev = zzC;
      const e = xRef - zzC;
      P.integral = clamp(P.integral + params.ki*e*dtC, -1, 1);
      const raw = params.kp*e + P.integral + params.kd*(-(P.vel - vRef));
      u = clamp(raw, -THETA_LIMIT, THETA_LIMIT);
      if (aRef !== 0) u += Math.asin(clamp(aRef/K_ROLL/G, -1, 1));
      if (Math.abs(target - zzC) > 0.003 && Math.abs(P.vel) < 0.03) P.stickT += dtC; else P.stickT = 0;
      if (P.stickT >= 0.10) u += 4*Math.PI/180*Math.sign(target - zzC);
      u = clamp(u, -THETA_LIMIT, THETA_LIMIT);
    } else if (this.algo === "lqi"){
      const Q = this.lqi;
      const innov = zzC - Q.xhat[0];
      for (let i=0;i<4;i++) Q.xhat[i] += L_OBS[i]*innov;
      const xh = [0,0,0,0];
      for (let i=0;i<4;i++){ let s = 0; for (let j=0;j<4;j++) s += AD_MAT[i][j]*Q.xhat[j]; xh[i] = s + BD_VEC[i]*Q.ulast; }
      Q.xhat = xh;
      Q.vf = 0.3*Q.vf + 0.7*Q.xhat[1];
      const e = Q.xhat[0] - target;
      if (!(aMeasV !== null && Math.abs(aMeasV) > 0.1)) Q.zint = clamp(Q.zint + (1/FS)*(-e), -0.15, 0.15);
      u = -(K_LQI[0]*(Q.xhat[0]-target) + K_LQI[1]*Q.vf + K_LQI[2]*Q.xhat[2] + K_LQI[3]*Q.xhat[3]) - K_LQI[4]*Q.zint;
      Q.zslow = 0.9*Q.zslow + 0.1*zzC;
      if (Math.abs(zzC - Q.zslow) > 0.006) Q.stallT = 0; else Q.stallT += dtC;
      if (Q.stallT > 0.25 && Math.abs(e) > 0.004) Q.nudgeT = 0.25;
      if (Q.nudgeT > 0){ u += 2*Math.PI/180*Math.sign(-e); Q.nudgeT -= dtC; }
      u = clamp(u, -THETA_LIMIT, THETA_LIMIT);
      Q.ulast = u;
    } else {
      const A = this.adrc;
      if (A.tg !== null && target !== A.tg){ A.z3 = 0; A.errInt = 0; A.stallT = 0; }
      A.tg = target;
      A.yf = 0.6*A.yf + 0.4*zzC;
      const y = A.yf;
      const eObs = y - A.z1, err = target - A.z1;
      const wo = 7, l1 = 3*wo, l2 = 3*wo*wo, l3 = wo*wo*wo;
      if (A.nudgeT > 0){ A.z1 += dtC*(A.z2 + l1*eObs); A.z2 += dtC*(l2*eObs + K_ROLL*G*A.u); }
      else { A.z1 += dtC*(A.z2 + l1*eObs); A.z2 += dtC*(A.z3 + l2*eObs + K_ROLL*G*A.u); A.z3 += dtC*(l3*eObs); }
      A.errInt = clamp(A.errInt + 4*err*dtC, -0.3, 0.3);
      const u0 = 11*err + A.errInt - 7*A.z2;
      u = (u0 - A.z3)/(K_ROLL*G);
      A.zslow = 0.9*A.zslow + 0.1*y;
      if (Math.abs(y - A.zslow) > 0.006) A.stallT = 0; else A.stallT += dtC;
      if (A.stallT > 0.25 && 0.004 < Math.abs(err) && Math.abs(err) < 0.03){ A.nudgeT = 0.05; u = 3*Math.PI/180*Math.sign(err); }
      A.nudgeT = Math.max(0, A.nudgeT - dtC);
      u = clamp(u, -THETA_LIMIT, THETA_LIMIT);
      A.u = u;
    }
    return u;
  }
};

/* ================= 主循环 ================= */
let simT = 0, ctrlTimer = 0, history = [];
const gauss2 = makeGauss(4242);

function step(dt){
  const aD = disturb === "car" ? car.accelTrue()*Math.cos(servo.theta) + vib.sample()
                               : vib.sample();
  const st = rk4([ball.x, ball.v, servo.theta, servo.omega], ctrlCmd, aD, dt);
  ball.x = st[0]; ball.v = st[1]; servo.theta = st[2]; servo.omega = st[3];
  if (disturb === "car") car.step(dt);
  ctrlTimer += dt;
  if (ctrlTimer >= 1/FS - 1e-12){
    z = cameraSample(ball.x, params.noise);
    let aM = null;
    if (disturb === "car"){
      const aTrue = car.accelTrue();
      imuBuf.push(aTrue + 0.05 + gauss2()*0.02);
      if (imuBuf.length > 2) imuBuf.shift();
      aM = imuBuf[0];
    }
    ctrlCmd = ctrl.step(1/FS, z, params.target, aM);
    ctrlTimer = 0;
  }
  simT += dt;
}

/* ================= 渲染 ================= */
const canvas = document.getElementById("canvas"), ctx = canvas.getContext("2d");
function resize(){ canvas.width = canvas.clientWidth; canvas.height = canvas.clientHeight; }
window.addEventListener("resize", resize); resize();

function draw(){
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const scale = Math.min(W*2.0, H*3.0);
  const ox = W*0.14, oy = H*0.58;                    // 铰链 D=(0.02,0.10) 的 canvas 位置
  const px = x => ox + (x - 0.02)*scale;             // 世界 x(m) -> canvas x
  const py = y => oy - (y - 0.10)*scale;             // 世界 y(m,向上) -> canvas y
  const th = clamp(servo.theta, thMin, thMax);       // 机构可达限位（与 GIF 动画一致）
  const dir = [Math.cos(th), Math.sin(th)];          // canvas y 向下：+theta 前端下倾
  const half = BEAM_L/2;                             // 球位置以水管中心为 0
  const tip = [ox + BEAM_L*scale*dir[0], oy + BEAM_L*scale*dir[1]];
  const bpos = [ox + (ball.x + half)*scale*dir[0], oy + (ball.x + half)*scale*dir[1]];
  // ---- 地面 + 铰链立柱 + 电机壳（电机在水管右端正下方，轴 A=(0.22,0.04)） ----
  ctx.lineCap = "butt";
  ctx.strokeStyle = "#475569"; ctx.lineWidth = 10;
  ctx.beginPath(); ctx.moveTo(px(-0.10), py(0)); ctx.lineTo(px(0.44), py(0)); ctx.stroke();
  ctx.strokeStyle = "#475569"; ctx.lineWidth = 4;
  ctx.beginPath(); ctx.moveTo(px(0.02), py(0)); ctx.lineTo(px(0.02), py(0.10)); ctx.stroke();
  ctx.fillStyle = "#334155"; ctx.strokeStyle = "#64748b"; ctx.lineWidth = 1;
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(px(0.185), py(0.048), 0.07*scale, 0.052*scale, 6);
  else ctx.rect(px(0.185), py(0.048), 0.07*scale, 0.052*scale);
  ctx.fill(); ctx.stroke();
  ctx.fillStyle = "#94a3b8"; ctx.font = "12px sans-serif"; ctx.textAlign = "center";
  ctx.fillText("stepper", px(0.22), py(0.075));
  // ---- 曲柄 A->B + 连杆 B->C（驱动水管右端 C；水管左端 D 固定铰链） ----
  const m = LINK.solve(th);
  if (m){
    ctx.lineCap = "round";
    ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 5;
    ctx.beginPath(); ctx.moveTo(px(m.A[0]), py(m.A[1])); ctx.lineTo(px(m.B[0]), py(m.B[1])); ctx.stroke();
    ctx.strokeStyle = "#94a3b8"; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(px(m.B[0]), py(m.B[1])); ctx.lineTo(px(m.C[0]), py(m.C[1])); ctx.stroke();
  }
  // 轴/铰点
  const joints = m ? [[m.A[0],m.A[1],"#e2e8f0"],[m.B[0],m.B[1],"#f59e0b"],[m.C[0],m.C[1],"#94a3b8"]] : [];
  joints.push([0.02, 0.10, "#475569"]);
  for (const [x, y, col] of joints){
    ctx.fillStyle = "#f8fafc"; ctx.strokeStyle = col; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(px(x), py(y), 4, 0, 2*Math.PI); ctx.fill(); ctx.stroke();
  }
  // 参考水平线（铰链高度）
  ctx.strokeStyle = "#334155"; ctx.setLineDash([4,4]); ctx.beginPath();
  ctx.moveTo(px(-0.08), oy); ctx.lineTo(px(0.44), oy); ctx.stroke(); ctx.setLineDash([]);
  // 水管位置刻度（中心为 0：-10/-5/0/+5/+10 cm，随摆杆旋转）
  ctx.font = "10px sans-serif"; ctx.textAlign = "center";
  for (const v of [-0.10, -0.05, 0, 0.05, 0.10]){
    const p0 = [ox + (v + half)*scale*dir[0], oy + (v + half)*scale*dir[1]];
    const perp = [Math.sin(th), Math.cos(th)];
    ctx.strokeStyle = "#b45309"; ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(p0[0] - 0.006*scale*perp[0], p0[1] - 0.006*scale*perp[1]);
    ctx.lineTo(p0[0] + 0.006*scale*perp[0], p0[1] + 0.006*scale*perp[1]);
    ctx.stroke();
    ctx.fillStyle = "#b45309";
    ctx.fillText(`${v >= 0 ? "+" : ""}${Math.round(v*100)}`,
                 p0[0] + 0.014*scale*perp[0], p0[1] + 0.014*scale*perp[1]);
  }
  // ±1cm 合格带（目标位置，中心为 0）
  ctx.fillStyle = "rgba(34,197,94,0.12)";
  const b0 = (params.target - 0.01 + half)*scale, b1 = (params.target + 0.01 + half)*scale;
  ctx.fillRect(ox + b0*dir[0] - 3, oy + b0*dir[1] - 26, (b1 - b0) + 6, 52);
  // 摆杆
  ctx.strokeStyle = "#e2e8f0"; ctx.lineWidth = 7; ctx.lineCap = "round";
  ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(tip[0], tip[1]); ctx.stroke();
  // 铰链
  ctx.fillStyle = "#7dd3fc"; ctx.beginPath(); ctx.arc(ox, oy, 5, 0, 2*Math.PI); ctx.fill();
  // 球
  ctx.fillStyle = "#38bdf8"; ctx.beginPath(); ctx.arc(bpos[0], bpos[1], 8, 0, 2*Math.PI); ctx.fill();
  ctx.strokeStyle = "#0c4a6e"; ctx.lineWidth = 2; ctx.stroke();
  // 目标
  const tpos = [ox + (params.target + half)*scale*dir[0], oy + (params.target + half)*scale*dir[1]];
  ctx.strokeStyle = "#f87171"; ctx.lineWidth = 3;
  ctx.beginPath(); ctx.moveTo(tpos[0], tpos[1]-12); ctx.lineTo(tpos[0], tpos[1]+12); ctx.stroke();
  // 扰动箭头
  if (Math.abs(aDisp) > 0.01){
    const s = 0.8*Math.sign(aDisp);
    ctx.strokeStyle = "#4ade80"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(bpos[0]-s*30, bpos[1]); ctx.lineTo(bpos[0]+s*12, bpos[1]);
    ctx.lineTo(bpos[0]+s*8, bpos[1]-4); ctx.moveTo(bpos[0]+s*12, bpos[1]); ctx.lineTo(bpos[0]+s*8, bpos[1]+4); ctx.stroke();
  }
  // 轨迹
  if (history.length > 1){
    ctx.strokeStyle = "rgba(56,189,248,0.5)"; ctx.lineWidth = 1.5;
    ctx.beginPath();
    const hmax = Math.max(...history.map(h=>Math.abs(h.x)))*1.2 + 0.01;
    for (let i=0;i<history.length;i++){
      const hx = ox + (history[i].x + half)*scale*dir[0];
      const hy = oy - (history[i].x/hmax)*40;
      if (i===0) ctx.moveTo(hx, hy); else ctx.lineTo(hx, hy);
    }
    ctx.stroke();
  }
  // 文本
  ctx.fillStyle = "#94a3b8"; ctx.font = "12px sans-serif";
  ctx.fillText(`t=${simT.toFixed(2)}s  x=${(ball.x*100).toFixed(1)}cm  θ=${(servo.theta*180/Math.PI).toFixed(1)}°  a_d=${aDisp.toFixed(2)}`, 10, H-10);
  ctx.fillText("目标：点按摆杆任意位置设置", W*0.55, H-10);
}

let aDisp = 0, ctrlCmd = 0, last = performance.now(), acc = 0;
function loop(now){
  const tscale = params.tscale;
  const stepReal = Math.min((now - last)/1000, 0.05); last = now;
  acc += stepReal*tscale;
  let steps = 0;
  while (acc >= DT && steps < 50){ aDisp = disturb==="car" ? car.accelTrue()*Math.cos(servo.theta) + vib.sample() : vib.sample(); step(DT); acc -= DT; steps++; }
  history.push({t: simT, x: ball.x}); if (history.length > 600) history.shift();
  document.getElementById("status").textContent =
    `t=${simT.toFixed(1)}s  x=${(ball.x*100).toFixed(1)}cm  θ=${(servo.theta*180/Math.PI).toFixed(1)}°  cmd=${(ctrlCmd*180/Math.PI).toFixed(1)}°`;
  draw();
  requestAnimationFrame(loop);
}

/* ================= 控件 ================= */
function bindSlider(id, valId, key, fmt, fn){
  const el = document.getElementById(id);
  el.addEventListener("input", ()=>{ params[key] = parseFloat(el.value); document.getElementById(valId).textContent = fmt(params[key]); if (fn) fn(); });
}
bindSlider("kp","kpVal","kp",v=>v.toFixed(2));
bindSlider("ki","kiVal","ki",v=>v.toFixed(2));
bindSlider("kd","kdVal","kd",v=>v.toFixed(2));
bindSlider("noise","noiseVal","noise",v=>(v*1000).toFixed(1));
bindSlider("vib","vibVal","vib",v=>v.toFixed(3), ()=>{ vib = new BandNoise(params.vib, 30, DT, 7); });
bindSlider("mu","muVal","mu",v=>v.toFixed(3), ()=>{ mu_rs = params.mu; });
bindSlider("tscale","tsVal","tscale",v=>v.toFixed(1));
document.getElementById("targetSlider").addEventListener("input", ()=>{
  params.target = parseFloat(document.getElementById("targetSlider").value);
  document.getElementById("targetVal").textContent = params.target.toFixed(2);
});
document.getElementById("algo").addEventListener("change", e=>{ algo = e.target.value; ctrl.algo = algo; resetAll(); });
document.getElementById("disturb").addEventListener("change", e=>{ disturb = e.target.value; resetAll(); });
document.getElementById("resetBtn").addEventListener("click", resetAll);

canvas.addEventListener("pointerdown", e=>{
  const rect = canvas.getBoundingClientRect();
  const px = e.clientX - rect.left;
  const scale = Math.min(canvas.width*0.75, canvas.height*2.2)/(BEAM_L*1.15);
  const ox = canvas.width*0.12;
  const x = (px - ox)/scale - BEAM_L/2;   // 水管中心为 0
  params.target = clamp(x, -0.1, 0.1);
  document.getElementById("targetSlider").value = params.target;
  document.getElementById("targetVal").textContent = params.target.toFixed(2);
  ctrl.pid.targetPrev = null; ctrl.pid.prof = null;
});

resetAll();
requestAnimationFrame(loop);
</script>
</body>
</html>
"""


def write_interactive_panel(path=None):
    """生成单文件 HTML 交互面板（canvas + JS RK4 + 滑杆 + 算法切换 + 拖动目标）。"""
    from ..control.lqr import linear_model, design_lqi, kalman_gain
    from ..model.params import Params
    p = Params()
    Ad, Bd, _ = linear_model(p)
    K = design_lqi(p)
    L = kalman_gain(p)
    html = (
        _HTML_TEMPLATE
        .replace("__AD__", json.dumps([[round(float(v), 8) for v in row] for row in Ad]))
        .replace("__BD__", json.dumps([round(float(v), 8) for v in Bd.ravel()]))
        .replace("__K__", json.dumps([round(float(v), 6) for v in K]))
        .replace("__L__", json.dumps([round(float(v), 8) for v in L]))
    )
    path = path or os.path.join(RESULTS_DIR, "interactive_panel.html")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return os.path.abspath(path)


if __name__ == "__main__":
    print(write_interactive_panel())
