# 夜雨寄北 · 三维

李商隐《夜雨寄北》做成的四件东西：一段 60 秒的 4K 光追短片、一幅光追立轴、一个可编辑的 Blender 工程、一个能漫游的交互网页。

> 君问归期未有期，巴山夜雨涨秋池。
> 何当共剪西窗烛，却话巴山夜雨时。

这首诗只有二十八个字，却写了两个时空：**今夜**，巴山，一个人，雨在下，池水在涨；**他日**，西窗，两个人，剪着烛芯，说起今夜。诗人站在今夜想象他日，又让他日回头看今夜。所以本作搭了两处完整的场景：
- 今夜·巴山：雨里的山、院子、秋池、芭蕉、檐下的灯笼，屋里写信的人。
- 他日·西窗：月光、宽窗、朱漆小几、烛，两个人。

镜头在两处之间来回，网页里可以把两处放在同一时刻并排看。

- **在线网页**：https://wanglu2016.github.io/yeyu-jibei/
- **视频页**：https://wanglu2016.github.io/yeyu-jibei/video.html
- **仓库**：https://github.com/wanglu2016/yeyu-jibei

![立轴](cover.jpg)

## 四件成果

| 成果 | 文件 | 说明 |
|---|---|---|
| 短片（4K） | `download/yeyu-jibei-4k.mp4.part1–3` | 3840×2160，24 帧/秒，60 秒，H.264，带竖排字幕与声音；GitHub 单文件不能超过 100 MB，所以切成三段，合并方法见下 |
| 短片（在线版） | `video/yeyu-jibei-720p.mp4` | 1280×720，网页和视频页用这个 |
| 立轴 | `scroll/yeyu-jibei-scroll.jpg`、`scroll/yeyu-jibei-scroll-raw.png` | 装裱好的整幅；未装裱的画心原图 |
| Blender 工程 | `download/yeyu-jibei.blend.part1–2` | 两处场景、三个带骨架的人、全片动画、九个镜头标记、灯、打包的声音；按 F12 用 Cycles 渲染当前帧 |
| 交互网页 | `index.html` | 标准、轻量两档 WebGL，加上无 WebGL 时的兼容模式；手机能用 |

### 合并分段下载的文件

Linux / macOS：
```
cat yeyu-jibei-4k.mp4.part* > yeyu-jibei-4k.mp4
cat yeyu-jibei.blend.part* > yeyu-jibei.blend
sha256sum -c SHA256SUMS.txt
```
Windows（命令提示符）：
```
copy /b yeyu-jibei-4k.mp4.part1+yeyu-jibei-4k.mp4.part2+yeyu-jibei-4k.mp4.part3 yeyu-jibei-4k.mp4
copy /b yeyu-jibei.blend.part1+yeyu-jibei.blend.part2 yeyu-jibei.blend
```
4K 片合并后 213 MB（H.264，约 28 Mbps）；Blender 工程合并后 169 MB。校验值在 `download/SHA256SUMS.txt`。

下载直链：
- 4K 片：[part1](https://github.com/wanglu2016/yeyu-jibei/raw/main/download/yeyu-jibei-4k.mp4.part1)、[part2](https://github.com/wanglu2016/yeyu-jibei/raw/main/download/yeyu-jibei-4k.mp4.part2)、[part3](https://github.com/wanglu2016/yeyu-jibei/raw/main/download/yeyu-jibei-4k.mp4.part3)
- Blender 工程：[part1](https://github.com/wanglu2016/yeyu-jibei/raw/main/download/yeyu-jibei.blend.part1)、[part2](https://github.com/wanglu2016/yeyu-jibei/raw/main/download/yeyu-jibei.blend.part2)
- 720p 在线版：[yeyu-jibei-720p.mp4](https://github.com/wanglu2016/yeyu-jibei/raw/main/video/yeyu-jibei-720p.mp4)
- 立轴：[装裱版](https://github.com/wanglu2016/yeyu-jibei/raw/main/scroll/yeyu-jibei-scroll.jpg)、[画心原图](https://github.com/wanglu2016/yeyu-jibei/raw/main/scroll/yeyu-jibei-scroll-raw.png)
- 离线网页：[yeyu-jibei-site.zip](https://github.com/wanglu2016/yeyu-jibei/raw/main/download/yeyu-jibei-site.zip)

## 短片

九个镜头：

| 镜头 | 时间 | 内容 | 字幕 |
|---|---|---|---|
| S1 巴山远景 | 0–7 秒 | 从雨里的山谷上空飞向一扇亮着的窗 | 君问归期未有期 |
| S2 雨打芭蕉 | 7–14 秒 | 窗外芭蕉，雨点打在叶上 | |
| S3 秋池涨水 | 14–21 秒 | 池水涨起 14 厘米，没过一级石阶 | 巴山夜雨涨秋池 |
| S4 窗下写信 | 21–29 秒 | 写信的人停笔，抬头看烛 | |
| S5 烛花 | 29–35 秒 | 推进烛焰，长长的烛芯结了烛花 | 何当共剪西窗烛 |
| S6 剪烛 | 35–43 秒 | 他日·西窗，一双手拿交股剪剪去烛花 | |
| S7 却话 | 43–51 秒 | 过君的肩，看对面的人说话 | 却话巴山夜雨时 |
| S8 西窗月 | 51–56 秒 | 月光穿过直棂窗 | |
| S9 巴山夜雨 | 56–60 秒 | 回到今夜的窗，雨还在下；片尾题名 | |

- **君**：留白。只拍背影和手，不交代是妻子还是友人。题目有「寄北」「寄内」两种传本，学界对这首诗写给谁、写于何年一直有争论（见 `notes/history.md`）。
- **没有旁白**：竖排原文字幕，加上程序合成的古琴和雨声。

## 网页怎么用

- **影片**：和短片同一条时间轴；可以暂停、慢放（0.25×、0.5×）、逐帧前后走，也可以点镜头按钮跳转。
- **从此刻进入漫游**：在任何一帧按下，就以这一帧的机位进入自由漫游。拖动转视角，滚轮或双指缩放，WASD 或方向键走动。
- **同刻双窗**：屏幕一分为二，左边今夜·巴山，右边他日·西窗，两边是同一时刻。
- **涨秋池**：拖动雨量和时长，看池水涨多少、没过几级石阶。
- **归期**：从梓州到长安的路程，按唐代的日程推算要走多少天。法定日程依《唐六典》卷三：马日七十里，步及驴五十里，车三十里。
- **画质**：标准、轻量自动选择，也可以用 `?tier=std`、`?tier=lite`、`?tier=compat` 指定。没有 WebGL 时自动进入兼容模式（视频加图文）。

下载离线版 `download/yeyu-jibei-site.zip`，解压后双击 `index.html` 即可使用。

## 怎么做的

全部由程序生成，不用外部模型素材（人体底模用 MakeHuman 的 CC0 基础网格）。

- **造型**：带符号距离场（SDF）建模，用窄带 marching cubes 提取网格。
  - 屋：悬山顶，板瓦、筒瓦、瓦当、滴水、鸱尾、椽、博风板。
  - 植物：撕裂成条的芭蕉、竹、残荷；山上是马尾松、柏木、阔叶杂木三种团簇树冠和灌丛。
  - 道具：唐式交股剪、箕形砚、烛台。
- **人物**：MakeHuman 的头和手，袍是结构化的衣褶，加上幞头、须眉和自制骨架。
  - 写字：两骨 IK 加手指弯曲。
  - 说话：下颌开合。
  - 眨眼。
- **渲染器**：自写的 CPU 光线追踪器（`src/render/yeyu.cpp`，Embree 4 加 OpenMP），从 wanglu2016/mizhou 的渲染器改起。
  - 光：逐顶点烘焙天空遮蔽和一次反弹，球面光软阴影。
  - 窗：窗纸透光，窗纸上的人影是追踪出来的。
  - 皮肤：包裹式次表面散射，加毛孔法线。
  - 水与湿面：湿地面和瓦有镜面反射，水面有雨点涟漪。
  - 雨：在随雨下落的坐标系里做三维 DDA；檐下和屋里不下雨。
  - 烛焰：体积焰。
  - 后期：景深、泛光、带重投影的时间累积。
- **声音**：numpy 合成。
  - 古琴：Karplus–Strong 拨弦，加滑音和泛音。
  - 雨：粉红噪声雨声，雨点、檐滴、池面声都按时间线排。
  - 其他：剪刀声、秋虫，最后加混响。
- **网页**：three.js，数据转成 base64 放在 `.js` 里，所以离线也能直接打开。

## 做到了什么，还差什么

**做到了**
- **两个时空**：巴山与西窗两处完整场景同在一个世界坐标里，影片在两处之间剪接；网页可以把两处的同一时刻并排看（同刻双窗）。
- **光追成片**：60 秒 4K 全部由自写的 CPU 光线追踪器渲染。在 2 核、无显卡的机器上实测每帧 4.8–21 秒（雨中外景最慢，西窗月最快），1440 帧共约 4.5 小时，分九段渲染、可续跑。
  - 光：烛光与灯笼的软阴影；窗纸透光，透出写信人的影子。
  - 雨与水：雨丝、湿瓦与湿石的反光、池面雨点涟漪。
  - 烛焰：体积焰。
  - 后期：景深与拉焦。
- **人物**：面孔与手用 MakeHuman 的解剖结构。写字有腕、指的动作，停笔看烛；君剪烛；对坐的人说话时下颌开合、抬手。君只拍背影和手（留白）。
- **近景道具**：唐式交股剪、蜡烛与烛花、箕形砚、信纸上的字，都经得起特写。
- **立轴**：2400×5714 的光追画心，16 次采样，装裱后 2976×9986。
- **考据**：考据与推演分开写在 `notes/history.md`。
  - 二千九百里出自《旧唐书》。
  - 陆行之程出自《唐六典》卷三。
  - 交股剪的尺寸参照大都会博物馆藏品。
  - 写作年代与「寄北」「寄内」的争论，两说并列。

**还差**
- **S4 近景的额头**：写信人的额头在幞头下沿附近有一块明暗接缝，4K 近景里看得出来，原因还没查清；另外 S2 芭蕉镜头前景叶子偏暗，S3 雨中的池面偏青白。
- **漫游时的留白**：影片里君只露背影和手，但网页漫游可以自由绕到君的正面。
- **人物仍偏「模型感」**：袍子是手做的结构化衣褶，不是布料模拟，近看偏硬；皮肤有次表面散射，但没有细的汗毛与皮下血色变化。要更好，需要能自碰撞的布料模拟（Blender cloth 加自碰撞，或 Marvelous Designer），每个镜头几小时。
- **远景**：S1 是雨夜的远山，只能靠雾的层次撑。山上的树是团簇树冠，远看可以，近看不如溪山的崖壁和林木细。
- **网页与影片的差距**：网页用 three.js 光栅化，没有光追的透光窗纸、体积焰和雨中反光。标准档 59 MB、轻量档 25 MB。只在本机用 Chrome 的软件渲染（swiftshader）测过桌面与手机尺寸，没有在真实手机上测过。
- **Blender 工程**：工程里能用 Cycles 渲任一帧，但雨、体积焰、窗纸透光这几样只在自写的渲染器里有，Blender 里是近似（雨用粒子）。物体按材质与部件合并，130 个物体、655 万个面，不如溪山拆得细。
- **声音**：琴声是物理模型合成，不是真琴录音，音色偏干净。

## 复建

```
bash src/setup.sh                      # Embree、Blender 的 Python 模块 bpy 4.5、MakeHuman 数据、字体
bash src/compile.sh                    # 编译渲染器 src/yeyu
python src/film.py 1440 work/scene.bin # 生成全片场景（约 3 分钟）
python src/sound.py work/sound.wav work/scene_shots.json
python src/render_film.py work/scene.bin work/4k 3840   # 分段渲染，可续跑
python src/encode.py work/4k/film_nocap.mp4 work/sound.wav work/yeyu-jibei-4k.mp4 work/scene_shots.json
python src/encode.py work/4k/film_nocap.mp4 work/sound.wav video/yeyu-jibei-720p.mp4 work/scene_shots.json --online 1280
python src/scroll.py work/scroll 2400 16
python src/blend.py work/yeyu-jibei.blend work/sound.wav
python src/export_web.py . && bash web/build.sh
```
Blender 相关的脚本用 bpy 4.5 所在的 Python 运行（`setup.sh` 建的 bvenv）。

## 目录

```
index.html  video.html  app.bundle.js  data/  fonts/  video/   网页
scroll/     立轴
download/   4K 原片、Blender 工程（分段）、离线网页包、SHA256SUMS.txt
src/        全部生成脚本与渲染器源码；web/src 是网页源码
notes/      考据笔记 history.md、样张、对照图
PROGRESS.md 制作日志
```

## 来源与许可

| 内容 | 来源 | 许可 |
|---|---|---|
| 人体底模、表情与体型目标 | MakeHuman 1.x 基础网格 | CC0 |
| 字幕字体 | 马善政毛笔楷书 Ma Shan Zheng | SIL OFL 1.1 |
| 信纸与诗堂字体 | 霞鹜文楷 LXGW WenKai TC | SIL OFL 1.1 |
| 网页字体 | 思源宋体 Noto Serif SC（按用字裁剪） | SIL OFL 1.1 |
| three.js | three.js r170 | MIT |
| Embree | Intel Embree 4.4 | Apache 2.0 |
| 本作的脚本、渲染器、影片、图 | 本仓库 | 代码 MIT；影片与图 CC BY 4.0 |
