#!/usr/bin/env python
"""把最新渲染发布到固定查看目录（文件名永远不变，每次覆盖）。

用法: python publish_viewer.py --views <jpg> --rotate <mp4> --camview <jpg> --rgb <jpg> --note "说明"

之后用户只需打开:
    experiments/log/mvp/查看/index.html
"""
import argparse
import shutil
import subprocess
from pathlib import Path

VIEW_DIR = Path("/home/jwshan/hsieh_codes/wyl/pgnd_clean/experiments/log/mvp/查看")
FIXED = {
    "views": "01_八视角.jpg",
    "rotate": "02_旋转视频.mp4",
    "camview": "03_同视角对比.jpg",
    "rgb": "04_原图对照.jpg",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views")
    ap.add_argument("--rotate")
    ap.add_argument("--camview")
    ap.add_argument("--rgb")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    VIEW_DIR.mkdir(parents=True, exist_ok=True)
    copied = []
    for key, fname in FIXED.items():
        src = getattr(args, key)
        if src and Path(src).exists():
            shutil.copy2(src, VIEW_DIR / fname)
            copied.append((fname, src))

    ts = subprocess.run(["date", "+%Y-%m-%d %H:%M"], capture_output=True, text=True).stdout.strip()
    lines = [f"更新时间: {ts}", f"来源说明: {args.note}", ""]
    for fname, src in copied:
        lines.append(f"{fname}  ←  {src}")
    (VIEW_DIR / "说明.txt").write_text("\n".join(lines) + "\n")

    # index.html：一个文件看全部
    imgs = []
    for key in ["views", "camview", "rgb"]:
        if getattr(args, key):
            imgs.append(f'<h3>{FIXED[key]}</h3><img src="{FIXED[key]}" style="width:100%;max-width:1400px;border:1px solid #444">')
    vid = (f'<h3>{FIXED["rotate"]}</h3>'
           f'<video src="{FIXED["rotate"]}" controls style="width:100%;max-width:1400px"></video>'
           if args.rotate else "")
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>最新结果 {ts}</title>
<meta http-equiv="refresh" content="10">
<style>body{{background:#202124;color:#ddd;font-family:sans-serif;margin:24px}}h3{{margin-bottom:4px}}</style>
</head><body>
<h2>最新可视化结果（{ts}，10秒自动刷新）</h2>
<p>{args.note}</p>
{imgs[0] if len(imgs)>0 else ""}
{vid}
{''.join(imgs[1:])}
</body></html>"""
    (VIEW_DIR / "index.html").write_text(html)
    print(f"已发布 {len(copied)} 个文件 → {VIEW_DIR}")
    print(f"查看入口: {VIEW_DIR / 'index.html'}")


if __name__ == "__main__":
    main()
