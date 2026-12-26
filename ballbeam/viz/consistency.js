// 一致性脚本：复刻 Python 端 BallBeam + RollingFriction + StepperServo + PidBallController
// （零噪声、Euler 1ms、60Hz 控制、梯形参考+前馈+nudge），输出与 Python 相同的阶跃响应 JSON。
// 运行: node ballbeam/viz/consistency.js
"use strict";

const G = 9.81, K_ROLL = 5/7;
const STICK_EPS = 1e-6;
const TAU = 0.03, OMEGA_MAX = 200*Math.PI/180, ALPHA_MAX = 6000*Math.PI/180;
const FS = 60, DT = 0.001, THETA_LIMIT = 10*Math.PI/180;

function clamp(v, lo, hi){ return v < lo ? lo : (v > hi ? hi : v); }

// ---- RollingFriction（与 Python 一致） ----
function muF(v){ const av = Math.abs(v); if (av < 1e-6) return 0.02; return 0.01 + 0.01*Math.exp(-(av/0.01)*(av/0.01)); }
function frictionDecel(v, theta){ const n = G*Math.cos(theta); if (Math.abs(v) < 1e-6) return 0.02*n; return muF(v)*n*Math.sign(v); }

// ---- BallBeam.step（与 Python 一致） ----
function ballStep(ball, theta, aD, dt){
  const driving = K_ROLL*(G*Math.sin(theta) - aD);
  const brk = K_ROLL*0.02*G*Math.cos(theta);
  if (Math.abs(ball.v) <= STICK_EPS && Math.abs(driving) <= brk){ ball.v = 0; return; }
  const a = driving - K_ROLL*frictionDecel(ball.v, theta);
  ball.v += a*dt; ball.x += ball.v*dt;
}

// ---- StepperServo.step（与 Python 一致） ----
function servoStep(servo, cmd, dt){
  const kp = 1/(TAU*TAU), kd = 2/TAU;
  const a = clamp(kp*(cmd - servo.theta) - kd*servo.omega, -ALPHA_MAX, ALPHA_MAX);
  servo.omega = clamp(servo.omega + a*dt, -OMEGA_MAX, OMEGA_MAX);
  servo.theta += servo.omega*dt;
}

// ---- TrapezoidProfile（与 Python 一致） ----
function makeProfile(x0, x1){
  const s = x1 - x0, sign = s >= 0 ? 1 : -1, as_ = Math.abs(s);
  const vmax = 0.06, amax = 0.3, ta = vmax/amax, da = 0.5*amax*ta*ta;
  let t1, t2, t3, vp;
  if (as_ <= 2*da){ t1 = Math.sqrt(as_/amax); t2 = t1; t3 = 0; vp = amax*t1; }
  else { t1 = t3 = ta; t2 = (as_ - 2*da)/vmax; vp = vmax; }
  return { x0, x1, sign, amax, t1, t2, t3, vp,
    eval(t){
      if (t < t1) return [x0 + sign*0.5*amax*t*t, sign*amax*t];
      if (t < t1 + t2){ const d1 = 0.5*amax*t1*t1; return [x0 + sign*(d1 + vp*(t-t1)), sign*vp]; }
      if (t < t1 + t2 + t3){ const tr = t - t1 - t2; return [x1 - sign*0.5*amax*(t3-tr)**2, sign*(vp - amax*tr)]; }
      return [x1, 0];
    },
    accel(t){ if (t < t1) return sign*amax; if (t < t1 + t2) return 0; if (t < t1 + t2 + t3) return -sign*amax; return 0; } };
}

// ---- PidBallController.step（与 Python 一致） ----
function run(){
  const ball = {x:0, v:0}, servo = {theta:0, omega:0};
  let integral = 0, vel = 0, zPrev = 0, prof = null, profT = 0, stickT = 0;
  const out = { t: [], x: [], theta: [], cmd: [] };
  const target = 0.05, duration = 3.0, n = Math.round(duration/DT);
  let ctrlTimer = 1/FS, z = 0, cmd = 0, t = 0;   // 首个控制周期在 t=0 触发（与 Python 一致）
  const camBuf = [0, 0];                         // 1 帧延迟缓冲（与 Python Camera 一致）
  for (let i=0;i<n;i++){
    if (ctrlTimer >= 1/FS - 1e-12){
      const dtc = 1/FS;
      camBuf.push(ball.x); if (camBuf.length > 2) camBuf.shift();
      z = Math.round(camBuf[0]/0.001)*0.001;       // 理想摄像头（无噪声，1 帧延迟 + 1mm 量化）
      if (prof === null){ prof = makeProfile(zPrev, target); profT = 0; }
      const ev = prof.eval(profT), xRef = ev[0], vRef = ev[1], aRef = prof.accel(profT);
      profT += dtc;
      vel = 0.85*vel + 0.15*(z - zPrev)/Math.max(dtc, 1e-9); zPrev = z;
      const e = xRef - z;
      integral = clamp(integral + 0.3*e*dtc, -1, 1);
      let u = clamp(1.2*e + integral + 1.0*(-(vel - vRef)), -THETA_LIMIT, THETA_LIMIT);
      if (aRef !== 0) u += Math.asin(clamp(aRef/K_ROLL/G, -1, 1));
      if (Math.abs(target - z) > 0.003 && Math.abs(vel) < 0.03) stickT += dtc; else stickT = 0;
      if (stickT >= 0.10) u += 4*Math.PI/180*Math.sign(target - z);
      cmd = clamp(u, -THETA_LIMIT, THETA_LIMIT);
      ctrlTimer = 0;
    }
    servoStep(servo, cmd, DT);
    ballStep(ball, servo.theta, 0, DT);
    ctrlTimer += DT; t += DT;
    if (i % 60 === 0){ out.t.push(+(t).toFixed(6)); out.x.push(+ball.x.toFixed(8)); out.theta.push(+servo.theta.toFixed(8)); out.cmd.push(+cmd.toFixed(8)); }
  }
  return out;
}

console.log(JSON.stringify(run()));
