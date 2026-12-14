#!/bin/bash
# 打包网页脚本：three.js 与 app.js 合成一个普通脚本（双击 index.html 离线也能用）
cd "$(dirname "$0")" && NODE_PATH=${NODE_PATH:-/home/claude/tools/web/node_modules} \
  ${ESBUILD:-/home/claude/tools/web/node_modules/.bin/esbuild} src/app.js --bundle --format=iife --minify --target=es2020 --outfile=../app.bundle.js --log-level=warning
