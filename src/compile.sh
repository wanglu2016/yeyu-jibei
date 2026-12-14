#!/bin/bash
# 编译渲染器。EMBREE 指向 Embree 4 的解压目录。
E=${EMBREE:-/home/claude/tools/embree}
cd "$(dirname "$0")/render" && g++ -std=c++17 -O3 -ffast-math -fno-strict-aliasing -march=native -fopenmp -I$E/include yeyu.cpp -L$E/lib -l:libembree4.so.4 -Wl,-rpath,$E/lib -o ../yeyu
