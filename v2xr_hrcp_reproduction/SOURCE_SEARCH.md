# HRCP 源码与发布状态

检索日期为 2026-11-15（北京时间）。目标论文为 Yuquan Yang、Hui Zhang、Wenyu Lu、Ziyin Zhang、Chuanming Zhang、Xiaohua Xu 的 CVPR 2026 论文，页码 24237–24247。已下载并核对正式 PDF，SHA256 为 `32055fb3aa29fdf4483472c5654550e28c418b9e13edc21e532d79c02530b1ba`。 [CVF 论文页](https://openaccess.thecvf.com/content/CVPR2026/html/Yang_Hybrid_Robust_Collaborative_Perception_with_LiDAR-4D_Radar_Fusion_under_Adverse_CVPR_2026_paper.html) · [正式 PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Yang_Hybrid_Robust_Collaborative_Perception_with_LiDAR-4D_Radar_Fusion_under_Adverse_CVPR_2026_paper.pdf)

| 查找对象 | 本次结果 |
|---|---|
| HRCP 作者官方实现 | **未找到**可核验的仓库或源码下载 |
| HRCP 第三方实现 | **未找到**实际实现混合协作、双向跨模态门控和自适应特征增强的独立项目 |
| HRCP 预训练权重 | **未找到**可关联到论文表 1 的权重或模型卡 |
| HRCP 补充材料 | **未找到**。CVF 的 Related Material 仅链接正文 PDF，按该条目命名测得常见补充 PDF 和 ZIP 路径均返回 HTTP 404 |
| HRCP 训练与评测配置 | **未找到**。第 4.3 节公开部分设置，缺少配方文件、数据清单和评测脚本 |
| HRCP 项目页、公开实现说明 | **未找到**可核验的独立项目页或额外实现文档。正式论文和通讯作者主页可访问 |

## 查询证据与覆盖范围

- **会议论文页和项目页。** 核对 CVF 论文页、会议日索引和 PDF 的可点击外链。论文页只给正文和引文信息，PDF 无外部 URI。独立项目页的反向检索未找到作者发布入口。CVPR 虚拟网站的检索受 robots 限制。 [CVF 会议日索引](https://openaccess.thecvf.com/CVPR2026?day=2026-06-06)
- **GitHub。** 用标题短语查名称、描述和 README，仓库接口返回 4 条。另查 `HRCP radar` 和 `BCMG AFE radar in:readme`，均为 0 条。未认证代码搜索返回 401，另用公开网页索引查论文名、作者及模块词。 [标题仓库查询](https://github.com/search?q=%22Hybrid+Robust+Collaborative+Perception%22+in%3Aname%2Cdescription%2Creadme&type=repositories) · [模块仓库查询](https://github.com/search?q=BCMG+AFE+radar+in%3Areadme&type=repositories)
- **Google 和公开网页索引。** Google 直接查询超时，备用公开网页索引按精确标题、作者组合、`BCMG AFE`、`code`、`checkpoint`、`supplemental`、`project page` 搜索。可核验命中是论文、书目、阅读笔记和相关项目。 [Google 查询](https://www.google.com/search?q=%22Hybrid+Robust+Collaborative+Perception%22+%22Yuquan+Yang%22+code+github)
- **arXiv。** 用标题短语及作者 Yang 的 API 查询返回 0 条，网页索引也未找到 HRCP 同名预印本。共同作者的其他协同感知工作另有独立论文。 [arXiv 查询](https://arxiv.org/search/?query=Hybrid+Robust+Collaborative+Perception&searchtype=title) · [同组 SGCP](https://arxiv.org/abs/2601.12524) · [同组 LGCP](https://arxiv.org/abs/2601.12749)
- **作者页面。** 通讯作者张辉的中科大主页列出 HRCP，书目未附代码或项目链接。第一作者书目条目指向 CVF。论文首页给出通讯作者地址，可用于后续请求发布材料。 [张辉主页](https://faculty.ustc.edu.cn/zhanghui/en/index/999781/list/index.htm) · [第一作者书目](https://dblp.uni-trier.de/pid/358/9919.html)

## 正面命中的归属

| 类别 | 入口 | 对 HRCP 的用途 |
|---|---|---|
| 论文索引 | [恶劣天气三维检测论文列表](https://github.com/ylwhxht/Awesome-3D_Object_Detection_in_Adverse_Weather) | HRCP 条目只链论文 |
| 论文索引 | [视觉恶劣天气论文列表](https://github.com/sunshangquan/Awesome-Computer-Vision-Adverse-Weather) | HRCP 代码栏为空 |
| 论文索引 | [恶劣天气图像融合综述](https://github.com/chdwyb/Adverse-Weather-Image-Fusion-Survey) | HRCP 条目只链论文 |
| 论文索引 | [MIMO-SAR Camera Fusion](https://github.com/cl-gao777/mimo-sar-camera-fusion) | 通过 GitHub README 接口确认 HRCP 项只链 CVF |
| 第三方阅读笔记 | [HRCP 论文解读](https://zhaoyang97.github.io/Paper-Notes/CVPR2026/autonomous_driving/hybrid_robust_collaborative_perception_with_lidar-4d_radar_fusion_under_adverse_/) | 文本解读，无可运行实现 |
| 相关项目的官方代码 | [V2X-R 与 MDD](https://github.com/ylwhxht/V2X-R) | 仿真数据、双模态加载与扩散去噪基线，可作底座 |
| 相关项目的官方代码 | [V2X-Radar 与 V2X-Radar-C](https://github.com/yanglei18/V2X-Radar) | 实采数据及其基线权重，HRCP 表 3 使用该数据 |
| 相关方法的官方代码 | [L4DR](https://github.com/ylwhxht/L4DR) | 单车双模态检测比较方法，另有自己的数据与配置 |

另外查询 V2X-R 的 `master` 和 V2X-Radar 的 `main` 文件树，未检出路径名含 `HRCP` 或 `BCMG` 的条目。以上结论限定于本次可公开验证的材料。重新审查时，优先核对作者给出的源码版本、权重、配置和逐帧评测产物是否对应同一个实验。
