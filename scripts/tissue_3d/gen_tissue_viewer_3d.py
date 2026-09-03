#!/usr/bin/env python
"""生成组织粒子体的交互式 3D 预览网页（three.js 内嵌，零网络，浏览器旋转/缩放）。

输出: mvp/查看/3D预览.html
用法: python gen_tissue_viewer_3d.py [--npz tissue_body_classmate_f1200.npz] [--max-pts 150000]
"""
import argparse
import base64
import shutil
from pathlib import Path

import numpy as np

MVP = Path("/home/jwshan/hsieh_codes/wyl/pgnd_clean/experiments/log/mvp")
VIEW_DIR = MVP / "查看"
THREE_DIR = Path("/tmp/three128")


def build_html(pts, n_total, note, plane_n, plane_d, out_path):
    three_js = (THREE_DIR / "three.min.js").read_text()
    orbit_js = (THREE_DIR / "OrbitControls.js").read_text()

    pts_b64 = base64.b64encode(pts.astype(np.float32).tobytes()).decode()
    n = len(pts)

    template = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>组织粒子体 3D 预览</title>
<style>
  body { margin:0; overflow:hidden; background:#dfe3e8; font-family:-apple-system,"PingFang SC",sans-serif; }
  #hud { position:absolute; top:14px; left:14px; background:rgba(255,255,255,.94);
         padding:10px 16px; border-radius:8px; font-size:14px; line-height:1.7;
         box-shadow:0 2px 10px rgba(0,0,0,.18); pointer-events:none; max-width:560px; }
</style>
</head>
<body>
<div id="hud"><b>grasp1 帧1200 组织粒子体（__NOTE__）</b><br>
粒子 __N__ / 全部 __NTOTAL__ &nbsp;|&nbsp; <span style="color:#666">左键拖拽=旋转 &nbsp;滚轮=缩放 &nbsp;右键拖拽=平移</span></div>
<script>__THREE_JS__</script>
<script>__ORBIT_JS__</script>
<script>
function b64toF32(b64) {
  const bin = atob(b64);
  const buf = new ArrayBuffer(bin.length);
  const u8 = new Uint8Array(buf);
  for (let i=0;i<bin.length;i++) u8[i] = bin.charCodeAt(i);
  return new Float32Array(buf);
}
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xdfe3e8);
const camera = new THREE.PerspectiveCamera(50, innerWidth/innerHeight, 0.001, 100);
const renderer = new THREE.WebGLRenderer({antialias:true});
renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);

const pts = b64toF32("__PTS_B64__");
const N = __N__;
const geom = new THREE.BufferGeometry();
const pos = new Float32Array(pts.buffer, 0, N*3);
geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
// 单色点云, 光照着色
const mat = new THREE.PointsMaterial({color:0x4a6fa5, size:0.004, sizeAttenuation:true});
const cloud = new THREE.Points(geom, mat);
scene.add(cloud);

// 台面平面参考(半透明浅盘)
const planeN = new THREE.Vector3(__PX__, __PY__, __PZ__);
const planeD = __PD__;
const p0 = planeN.clone().multiplyScalar(-planeD);
// 平面上的两个正交向量
let u1 = new THREE.Vector3(1,0,0).cross(planeN).normalize();
let u2 = planeN.clone().cross(u1).normalize();
const planeGeom = new THREE.PlaneGeometry(1.6, 1.6);
const planeMat = new THREE.MeshBasicMaterial({color:0x9aa5b1, side:THREE.DoubleSide, transparent:true, opacity:0.25});
const planeMesh = new THREE.Mesh(planeGeom, planeMat);
planeMesh.position.copy(p0);
planeMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0,0,1), planeN);
scene.add(planeMesh);

// 包围盒自动取景
const box = new THREE.Box3().setFromObject(cloud);
const center = box.getCenter(new THREE.Vector3());
const size = box.getSize(new THREE.Vector3());
const radius = size.length() * 0.7;
camera.position.set(center.x + radius*0.5, center.y + radius*0.4, center.z + radius*0.8);
camera.up.set(0,-1,0);
const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.target.copy(center);
controls.update();

// 光照
const amb = new THREE.AmbientLight(0xffffff, 0.55);
scene.add(amb);
const dir1 = new THREE.DirectionalLight(0xffffff, 1.1);
dir1.position.set(1, 1, 2);
scene.add(dir1);

function animate() { requestAnimationFrame(animate); controls.update(); renderer.render(scene, camera); }
animate();
addEventListener('resize', () => { camera.aspect = innerWidth/innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); });
</script>
</body></html>"""
    html = (template
            .replace("__THREE_JS__", three_js)
            .replace("__ORBIT_JS__", orbit_js)
            .replace("__PTS_B64__", pts_b64)
            .replace("__N__", str(n))
            .replace("__NTOTAL__", str(n_total))
            .replace("__NOTE__", note)
            .replace("__PX__", f"{plane_n[0]:.6f}")
            .replace("__PY__", f"{plane_n[1]:.6f}")
            .replace("__PZ__", f"{plane_n[2]:.6f}")
            .replace("__PD__", f"{plane_d:.6f}"))
    out_path.write_text(html)
    print(f"saved {out_path} ({len(html)/1e6:.1f}MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="tissue_body_classmate_f1200.npz")
    ap.add_argument("--max-pts", type=int, default=150000)
    ap.add_argument("--note", default="高度校准版 单色")
    args = ap.parse_args()

    d = np.load(MVP / args.npz)
    pts = d["particles"].astype(np.float32)
    plane_n = d["plane_n"]
    plane_d = float(d["plane_d"])
    n_total = len(pts)
    if len(pts) > args.max_pts:
        idx = np.random.default_rng(0).choice(len(pts), args.max_pts, replace=False)
        pts = pts[idx]
    build_html(pts, n_total, args.note, plane_n, plane_d, VIEW_DIR / "3D预览.html")


if __name__ == "__main__":
    main()
