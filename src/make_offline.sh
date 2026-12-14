#!/bin/bash
# 打离线包：download/yeyu-jibei-site.zip。解压后双击 index.html 即可使用（数据都是 .js，不需要服务器）。
# 用法：bash src/make_offline.sh   （在仓库根目录或任意位置运行）
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; TMP="$(mktemp -d)"; D="$TMP/yeyu-jibei"
mkdir -p "$D"
cp -r "$ROOT"/index.html "$ROOT"/video.html "$ROOT"/app.bundle.js "$ROOT"/data "$ROOT"/fonts "$ROOT"/img "$ROOT"/README.md "$D"/
mkdir -p "$D/video" && cp "$ROOT/video/yeyu-jibei-720p.mp4" "$D/video/"
cp "$ROOT/cover.jpg" "$D/" 2>/dev/null || true
cat > "$D/使用说明.txt" <<'EOF'
夜雨寄北 · 交互探索（离线版）

1. 解压整个文件夹，不要只拿出 index.html。
2. 双击 index.html，用 Chrome、Edge、Firefox 或 Safari 打开即可使用，不需要联网。
3. 画质：电脑默认标准档；手机或较旧的电脑默认轻量档。也可以在地址末尾加 ?tier=lite 或 ?tier=std 指定，没有 WebGL 时自动进入兼容模式。
4. video.html 是影片页（720p 在线版）。4K 原片请到 https://github.com/wanglu2016/yeyu-jibei 下载。
EOF
mkdir -p "$ROOT/download"; rm -f "$ROOT/download/yeyu-jibei-site.zip"
(cd "$TMP" && zip -qr -9 "$ROOT/download/yeyu-jibei-site.zip" yeyu-jibei)
rm -rf "$TMP"; ls -la "$ROOT/download/yeyu-jibei-site.zip"
