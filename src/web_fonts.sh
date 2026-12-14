#!/bin/bash
# 按网页实际用字裁剪思源宋体（Noto Serif SC，SIL OFL 1.1）。需要 fonttools 与 brotli；NotoSerifSC-*.otf 来自 notofonts/noto-cjk 的 Serif/SubsetOTF/SC。
# 用法：bash src/web_fonts.sh /path/to/noto-cjk/Serif/SubsetOTF/SC
set -e; cd "$(dirname "$0")/.."; SRC="$1"
python3 - <<'PY'
txt = ''.join(open(p, encoding='utf-8').read() for p in ['index.html', 'web/src/app.js', 'video.html', 'src/film.py'])
txt += '君問歸期未有期巴山夜雨漲秋池何當共剪西窗燭卻話巴山夜雨時0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,:;!?()[]{}<>/+-*=%&@#·—…「」『』《》（），。、：；！？“”‘’×÷±→←↑↓'
open('/tmp/yy_chars.txt', 'w', encoding='utf-8').write(''.join(sorted(set(c for c in txt if ord(c) >= 32))))
PY
for w in Regular SemiBold; do pyftsubset "$SRC/NotoSerifSC-$w.otf" --text-file=/tmp/yy_chars.txt --flavor=woff2 --layout-features='*' --output-file=fonts/yy-serif-$w.woff2; done
