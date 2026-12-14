#!/bin/bash
# 夜雨寄北 | 准备依赖：Embree 4.4、Blender 4.5 的 bpy 模块、MakeHuman（CC0）数据、霞鹜文楷 TC（OFL）。
# 用法：bash src/setup.sh [工具目录，默认 ~/yeyu-tools]
set -e
T=${1:-$HOME/yeyu-tools}; mkdir -p "$T" && cd "$T"
[ -d embree ] || { curl -sSL -o embree.tgz https://github.com/RenderKit/embree/releases/download/v4.4.0/embree-4.4.0.x86_64.linux.tar.gz; mkdir -p embree; tar xzf embree.tgz -C embree; }
[ -d bvenv ] || { uv python install 3.11; uv venv -p 3.11 bvenv; VIRTUAL_ENV=$T/bvenv uv pip install "bpy==4.5.*" scikit-image scipy pillow; }
mkdir -p mh/t fonts
R=https://raw.githubusercontent.com/makehumancommunity/makehuman/master/makehuman/data
for f in 3dobjs/base.obj rigs/default.mhskel rigs/default_weights.mhw; do [ -s mh/$(basename $f) ] || curl -sSL -o mh/$(basename $f) $R/$f; done
for f in universal-male-young-averagemuscle-minweight universal-male-old-averagemuscle-minweight universal-female-young-averagemuscle-minweight \
         universal-male-young-averagemuscle-averageweight universal-male-old-averagemuscle-averageweight universal-female-young-averagemuscle-averageweight \
         asian-male-young asian-male-old asian-female-young; do
  [ -s mh/t/$f.target ] || curl -sSL -o mh/t/$f.target $R/targets/macrodetails/$f.target
done
[ -s fonts/lxgw.ttf ] || curl -sSL -o fonts/lxgw.ttf https://github.com/lxgw/LxgwWenKaiTC/releases/download/v1.330/LXGWWenKaiTC-Regular.ttf
echo "export EMBREE=$T/embree YY_MH=$T/mh YY_FONT=$T/fonts/lxgw.ttf YY_PY=$T/bvenv/bin/python"
