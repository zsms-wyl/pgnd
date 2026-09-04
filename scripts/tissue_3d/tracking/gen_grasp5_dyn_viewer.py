#!/usr/bin/env python
"""grasp5 组织形变 3D 动态播放器 (three.js, 自由视角 + 时间轴)

- 采样 N 帧的组织体粒子 → 预载进一个 html
- 页面: OrbitControls 自由旋转 + 播放/拖拽时间轴
- 组织随时间变形, 相机自由

用法: python gen_grasp5_dyn_viewer.py --every 5 --max-frames 60
"""
import argparse
import base64
from pathlib import Path

import cv2
import numpy as np

MVP = Path("/home/jwshan/hsieh_codes/wyl/pgnd_clean/experiments/log/mvp")
VIEW_DIR = Path("/home/jwshan/hsieh_codes/wyl/查看")
THREE_DIR = Path("/tmp/three128")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=495)
    ap.add_argument("--end", type=int, default=1320)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--max-pts", type=int, default=8000)
    args = ap.parse_args()

    frames = list(range(args.start, args.end, args.every))
    print(f"载入 {len(frames)} 帧组织体")
    # 每帧采样
    all_pts = []
    rng = np.random.default_rng(0)
    for f in frames:
        pf = MVP / f"grasp5_seq/bodies_fast/{f:06d}.npy"
        if not pf.exists():
            all_pts.append(np.zeros((0, 3), np.float32))
            continue
        P = np.load(pf)
        if len(P) > args.max_pts:
            idx = rng.choice(len(P), args.max_pts, replace=False)
            P = P[idx]
        all_pts.append(P.astype(np.float32))
    # 合并
    all_cat = np.concatenate([p for p in all_pts if len(p)]).astype(np.float32)
    n_per = [len(p) for p in all_pts]
    cum = np.concatenate([[0], np.cumsum(n_per)])
    # 台面平面(帧495)
    d0 = np.load(MVP / "tissue_body_grasp5_f495.npz")
    n = d0["plane_n"].astype(np.float64)
    dp = float(d0["plane_d"])
    center = all_cat.mean(0)
    radius = np.linalg.norm(all_cat - center, axis=1).max()

    pts_b64 = base64.b64encode(all_cat.tobytes()).decode()
    three_js = (THREE_DIR / "three.min.js").read_text()
    orbit_js = (THREE_DIR / "OrbitControls.js").read_text()
    N_TOTAL = len(all_cat)

    template = """<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8"><title>grasp5 组织动态 3D</title>
<style>
  body{margin:0;overflow:hidden;background:#20232a;font-family:sans-serif}
  #hud{position:absolute;top:12px;left:12px;color:#fff;background:rgba(0,0,0,.55);
       padding:8px 14px;border-radius:8px;font-size:14px;line-height:1.6}
  #ctrl{position:absolute;bottom:18px;left:50%;transform:translateX(-50%);
        background:rgba(0,0,0,.6);padding:10px 18px;border-radius:10px;color:#fff;
        display:flex;align-items:center;gap:14px;font-size:14px}
  input[type=range]{width:340px}
  button{background:#4a6fa5;color:#fff;border:none;padding:6px 14px;border-radius:6px;cursor:pointer;font-size:14px}
</style></head><body>
<div id="hud">grasp5 组织形变(抓取-夹持-释放)<br>
<span style="color:#999">左键=旋转 滚轮=缩放 右键=平移 | 时间轴拖拽/播放</span></div>
<div id="ctrl">
  <button id="btnPlay">播放</button>
  <span id="timeLabel">帧495</span>
  <input type="range" id="slider" min="0" max="__NFRAMES__" value="0">
  <span id="frameInfo">__NF__ 帧</span>
</div>
<script>__THREE_JS__</script>
<script>__ORBIT_JS__</script>
<script>
function b64toF32(b64){
  const bin=atob(b64);const buf=new ArrayBuffer(bin.length);
  const u8=new Uint8Array(buf);
  for(let i=0;i<bin.length;i++)u8[i]=bin.charCodeAt(i);
  return new Float32Array(buf);
}
const PTS = b64toF32("__PTS__");
const CUM = __CUM__;   // 每帧起点
const NFR = __NFR__;
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x20232a);
const camera = new THREE.PerspectiveCamera(50, innerWidth/innerHeight, 0.001, 100);
const renderer = new THREE.WebGLRenderer({antialias:true});
renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);

// 点云(全帧合并后按片段显示)
const geom = new THREE.BufferGeometry();
geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(PTS.length), 3));
const mat = new THREE.PointsMaterial({color:0x6fa8ff, size:0.0022, sizeAttenuation:true});
const cloud = new THREE.Points(geom, mat);
scene.add(cloud);

// 台面半透明盘
const planeN = new THREE.Vector3(__PX__, __PY__, __PZ__).normalize();
const planeD = __PD__;
const p0 = planeN.clone().multiplyScalar(-planeD);
let u1 = new THREE.Vector3(1,0,0).cross(planeN).normalize();
let u2 = planeN.clone().cross(u1).normalize();
const pg = new THREE.PlaneGeometry(__R__*4, __R__*4);
const pm = new THREE.MeshBasicMaterial({color:0x8899aa, side:THREE.DoubleSide, transparent:true, opacity:0.22});
const pmesh = new THREE.Mesh(pg, pm);
pmesh.position.copy(p0);
pmesh.quaternion.setFromUnitVectors(new THREE.Vector3(0,0,1), planeN);
scene.add(pmesh);

// 坐标轴参考
scene.add(new THREE.AxesHelper(__R__*1.2));

// 相机定位
const center = new THREE.Vector3(__CX__, __CY__, __CZ__);
camera.position.set(center.x+__R__*0.9, center.y+__R__*0.5, center.z+__R__*1.4);
camera.up.set(0,-1,0);
const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.target.copy(center);
controls.update();
const amb = new THREE.AmbientLight(0xffffff, 0.6);
scene.add(amb);
const dir1 = new THREE.DirectionalLight(0xffffff, 1.0);
dir1.position.set(1,2,3);
scene.add(dir1);

// 显示第 i 帧
let cur = 0;
function showFrame(i){
  cur = i;
  const s = CUM[i], e = CUM[i+1];
  const pos = geom.attributes.position.array;
  const view = PTS.subarray(s*3, e*3);
  for(let k=0;k<pos.length;k++) pos[k] = view[k] !== undefined ? view[k] : 0;
  geom.attributes.position.needsUpdate = true;
  geom.setDrawRange(0, e-s);
  document.getElementById('slider').value = i;
  document.getElementById('timeLabel').textContent = '帧' + (__F0__ + i*__EVERY__);
}
// 播放
let playing = false, timer = null;
function toggle(){
  playing = !playing;
  document.getElementById('btnPlay').textContent = playing?'暂停':'播放';
  if(playing){
    timer = setInterval(()=>{
      let i = cur+1;
      if(i >= NFR){ i = 0; }
      showFrame(i);
    }, 120);
  } else if(timer){ clearInterval(timer); timer=null; }
}
document.getElementById('btnPlay').onclick = toggle;
document.getElementById('slider').oninput = (e)=>{
  if(playing) toggle();
  showFrame(parseInt(e.target.value));
};
function animate(){ requestAnimationFrame(animate); controls.update(); renderer.render(scene,camera); }
animate();
addEventListener('resize',()=>{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);});
showFrame(0);
</script></body></html>"""
    html = (template
            .replace("__THREE_JS__", three_js)
            .replace("__ORBIT_JS__", orbit_js)
            .replace("__PTS__", pts_b64)
            .replace("__CUM__", "[" + ",".join(str(int(c)) for c in cum) + "]")
            .replace("__NFR__", str(len(frames)))
            .replace("__NF__", str(len(frames)))
            .replace("__F0__", str(frames[0]))
            .replace("__EVERY__", str(args.every))
            .replace("__PX__", f"{n[0]:.6f}").replace("__PY__", f"{n[1]:.6f}")
            .replace("__PZ__", f"{n[2]:.6f}").replace("__PD__", f"{dp:.6f}")
            .replace("__CX__", f"{center[0]:.4f}").replace("__CY__", f"{center[1]:.4f}")
            .replace("__CZ__", f"{center[2]:.4f}").replace("__R__", f"{radius:.4f}"))
    out = VIEW_DIR / "3D动态播放.html"
    out.write_text(html)
    print(f"saved {out} ({len(html)/1e6:.1f}MB, {N_TOTAL} 点 / {len(frames)} 帧)")


if __name__ == "__main__":
    main()
