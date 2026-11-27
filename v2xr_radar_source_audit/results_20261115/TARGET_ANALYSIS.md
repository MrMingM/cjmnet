# 逐目标与误检分层

恢复 / 丢失按同一帧的固定真值身份。新增 / 消失误检按框重叠做一对一空间配对。完整分组和逐场景见 RESULTS.json。

| 天气 | 对照 | 子组 | 目标 | 恢复 / 丢失 | 新增 / 消失误检（总计） |
|---|---|---|---|---|---|
|clean|A-B|all|6235|96 / 33|98 / 105|
|clean|A-B|ego_lidar_zero_neighbor_radar|342|31 / 5|见 JSON|
|clean|A-B|neighbor_lidar/1|5259|96 / 32|见 JSON|
|clean|A-B|radar_sources/1|3090|5 / 7|见 JSON|
|clean|A-B|radar_sources/2|2546|91 / 26|见 JSON|
|clean|C-D|all|6235|86 / 30|96 / 107|
|clean|C-D|ego_lidar_zero_neighbor_radar|342|23 / 5|见 JSON|
|clean|C-D|neighbor_lidar/1|5259|86 / 29|见 JSON|
|clean|C-D|radar_sources/1|3090|4 / 6|见 JSON|
|clean|C-D|radar_sources/2|2546|82 / 23|见 JSON|
|clean|A-C|all|6235|149 / 87|365 / 376|
|clean|A-C|ego_lidar_zero_neighbor_radar|342|16 / 4|见 JSON|
|clean|A-C|neighbor_lidar/1|5259|98 / 54|见 JSON|
|clean|A-C|radar_sources/1|3090|98 / 56|见 JSON|
|clean|A-C|radar_sources/2|2546|51 / 28|见 JSON|
|clean|B-D|all|6235|140 / 85|366 / 381|
|clean|B-D|ego_lidar_zero_neighbor_radar|342|6 / 2|见 JSON|
|clean|B-D|neighbor_lidar/1|5259|89 / 52|见 JSON|
|clean|B-D|radar_sources/1|3090|99 / 57|见 JSON|
|clean|B-D|radar_sources/2|2546|41 / 24|见 JSON|
|clean|A-D|all|6235|217 / 99|427 / 449|
|clean|A-D|ego_lidar_zero_neighbor_radar|342|35 / 5|见 JSON|
|clean|A-D|neighbor_lidar/1|5259|166 / 65|见 JSON|
|clean|A-D|radar_sources/1|3090|101 / 61|见 JSON|
|clean|A-D|radar_sources/2|2546|116 / 34|见 JSON|
|clean|A-M|all|6235|151 / 36|157 / 224|
|clean|A-M|ego_lidar_zero_neighbor_radar|342|41 / 4|见 JSON|
|clean|A-M|neighbor_lidar/1|5259|146 / 34|见 JSON|
|clean|A-M|radar_sources/1|3090|24 / 7|见 JSON|
|clean|A-M|radar_sources/2|2546|123 / 28|见 JSON|
|clean|E1-B|all|6235|63 / 51|119 / 120|
|clean|E1-B|ego_lidar_zero_neighbor_radar|342|10 / 5|见 JSON|
|clean|E1-B|neighbor_lidar/1|5259|60 / 47|见 JSON|
|clean|E1-B|radar_sources/1|3090|19 / 18|见 JSON|
|clean|E1-B|radar_sources/2|2546|42 / 33|见 JSON|
|clean|E2-B|all|6235|69 / 56|100 / 126|
|clean|E2-B|ego_lidar_zero_neighbor_radar|342|8 / 9|见 JSON|
|clean|E2-B|neighbor_lidar/1|5259|67 / 51|见 JSON|
|clean|E2-B|radar_sources/1|3090|23 / 23|见 JSON|
|clean|E2-B|radar_sources/2|2546|46 / 32|见 JSON|
|clean|E1-A|all|6235|52 / 103|134 / 128|
|clean|E1-A|ego_lidar_zero_neighbor_radar|342|9 / 30|见 JSON|
|clean|E1-A|neighbor_lidar/1|5259|48 / 99|见 JSON|
|clean|E1-A|radar_sources/1|3090|21 / 18|见 JSON|
|clean|E1-A|radar_sources/2|2546|29 / 85|见 JSON|
|clean|E2-A|all|6235|57 / 107|120 / 139|
|clean|E2-A|ego_lidar_zero_neighbor_radar|342|8 / 35|见 JSON|
|clean|E2-A|neighbor_lidar/1|5259|55 / 103|见 JSON|
|clean|E2-A|radar_sources/1|3090|24 / 22|见 JSON|
|clean|E2-A|radar_sources/2|2546|33 / 84|见 JSON|
|fog|A-B|all|6235|151 / 34|171 / 116|
|fog|A-B|ego_lidar_zero_neighbor_radar|1428|132 / 23|见 JSON|
|fog|A-B|neighbor_lidar/1|3204|68 / 28|见 JSON|
|fog|A-B|radar_sources/1|3090|8 / 5|见 JSON|
|fog|A-B|radar_sources/2|2546|143 / 27|见 JSON|
|fog|C-D|all|6235|144 / 29|175 / 73|
|fog|C-D|ego_lidar_zero_neighbor_radar|1428|132 / 17|见 JSON|
|fog|C-D|neighbor_lidar/1|3204|68 / 29|见 JSON|
|fog|C-D|radar_sources/1|3090|12 / 4|见 JSON|
|fog|C-D|radar_sources/2|2546|131 / 25|见 JSON|
|fog|A-C|all|6235|658 / 62|937 / 143|
|fog|A-C|ego_lidar_zero_neighbor_radar|1428|71 / 31|见 JSON|
|fog|A-C|neighbor_lidar/1|3204|47 / 40|见 JSON|
|fog|A-C|radar_sources/1|3090|573 / 20|见 JSON|
|fog|A-C|radar_sources/2|2546|85 / 39|见 JSON|
|fog|B-D|all|6235|646 / 52|966 / 125|
|fog|B-D|ego_lidar_zero_neighbor_radar|1428|58 / 12|见 JSON|
|fog|B-D|neighbor_lidar/1|3204|50 / 44|见 JSON|
|fog|B-D|radar_sources/1|3090|576 / 18|见 JSON|
|fog|B-D|radar_sources/2|2546|69 / 33|见 JSON|
|fog|A-D|all|6235|766 / 55|1056 / 160|
|fog|A-D|ego_lidar_zero_neighbor_radar|1428|172 / 17|见 JSON|
|fog|A-D|neighbor_lidar/1|3204|92 / 46|见 JSON|
|fog|A-D|radar_sources/1|3090|581 / 20|见 JSON|
|fog|A-D|radar_sources/2|2546|185 / 33|见 JSON|
|fog|A-M|all|6235|185 / 46|224 / 348|
|fog|A-M|ego_lidar_zero_neighbor_radar|1428|137 / 30|见 JSON|
|fog|A-M|neighbor_lidar/1|3204|91 / 34|见 JSON|
|fog|A-M|radar_sources/1|3090|23 / 9|见 JSON|
|fog|A-M|radar_sources/2|2546|160 / 34|见 JSON|
|fog|E1-B|all|6235|83 / 128|147 / 253|
|fog|E1-B|ego_lidar_zero_neighbor_radar|1428|45 / 42|见 JSON|
|fog|E1-B|neighbor_lidar/1|3204|58 / 40|见 JSON|
|fog|E1-B|radar_sources/1|3090|23 / 80|见 JSON|
|fog|E1-B|radar_sources/2|2546|60 / 48|见 JSON|
|fog|E2-B|all|6235|97 / 142|177 / 267|
|fog|E2-B|ego_lidar_zero_neighbor_radar|1428|52 / 45|见 JSON|
|fog|E2-B|neighbor_lidar/1|3204|60 / 44|见 JSON|
|fog|E2-B|radar_sources/1|3090|31 / 90|见 JSON|
|fog|E2-B|radar_sources/2|2546|66 / 51|见 JSON|
|fog|E1-A|all|6235|59 / 221|154 / 315|
|fog|E1-A|ego_lidar_zero_neighbor_radar|1428|24 / 130|见 JSON|
|fog|E1-A|neighbor_lidar/1|3204|41 / 63|见 JSON|
|fog|E1-A|radar_sources/1|3090|20 / 80|见 JSON|
|fog|E1-A|radar_sources/2|2546|37 / 141|见 JSON|
|fog|E2-A|all|6235|70 / 232|161 / 306|
|fog|E2-A|ego_lidar_zero_neighbor_radar|1428|30 / 132|见 JSON|
|fog|E2-A|neighbor_lidar/1|3204|46 / 70|见 JSON|
|fog|E2-A|radar_sources/1|3090|29 / 91|见 JSON|
|fog|E2-A|radar_sources/2|2546|40 / 141|见 JSON|
|snow|A-B|all|6235|152 / 60|114 / 118|
|snow|A-B|ego_lidar_zero_neighbor_radar|605|52 / 12|见 JSON|
|snow|A-B|neighbor_lidar/1|4970|144 / 60|见 JSON|
|snow|A-B|radar_sources/1|3090|10 / 11|见 JSON|
|snow|A-B|radar_sources/2|2546|142 / 48|见 JSON|
|snow|C-D|all|6235|164 / 64|114 / 124|
|snow|C-D|ego_lidar_zero_neighbor_radar|605|48 / 9|见 JSON|
|snow|C-D|neighbor_lidar/1|4970|158 / 64|见 JSON|
|snow|C-D|radar_sources/1|3090|8 / 12|见 JSON|
|snow|C-D|radar_sources/2|2546|156 / 51|见 JSON|
|snow|A-C|all|6235|477 / 141|653 / 556|
|snow|A-C|ego_lidar_zero_neighbor_radar|605|25 / 8|见 JSON|
|snow|A-C|neighbor_lidar/1|4970|332 / 111|见 JSON|
|snow|A-C|radar_sources/1|3090|339 / 71|见 JSON|
|snow|A-C|radar_sources/2|2546|134 / 64|见 JSON|
|snow|B-D|all|6235|477 / 133|651 / 560|
|snow|B-D|ego_lidar_zero_neighbor_radar|605|25 / 9|见 JSON|
|snow|B-D|neighbor_lidar/1|4970|335 / 104|见 JSON|
|snow|B-D|radar_sources/1|3090|334 / 69|见 JSON|
|snow|B-D|radar_sources/2|2546|139 / 58|见 JSON|
|snow|A-D|all|6235|592 / 156|711 / 624|
|snow|A-D|ego_lidar_zero_neighbor_radar|605|71 / 15|见 JSON|
|snow|A-D|neighbor_lidar/1|4970|443 / 128|见 JSON|
|snow|A-D|radar_sources/1|3090|342 / 78|见 JSON|
|snow|A-D|radar_sources/2|2546|246 / 71|见 JSON|
|snow|A-M|all|6235|274 / 54|178 / 267|
|snow|A-M|ego_lidar_zero_neighbor_radar|605|69 / 8|见 JSON|
|snow|A-M|neighbor_lidar/1|4970|266 / 53|见 JSON|
|snow|A-M|radar_sources/1|3090|25 / 8|见 JSON|
|snow|A-M|radar_sources/2|2546|249 / 43|见 JSON|
|snow|E1-B|all|6235|124 / 154|159 / 195|
|snow|E1-B|ego_lidar_zero_neighbor_radar|605|20 / 17|见 JSON|
|snow|E1-B|neighbor_lidar/1|4970|117 / 146|见 JSON|
|snow|E1-B|radar_sources/1|3090|31 / 61|见 JSON|
|snow|E1-B|radar_sources/2|2546|91 / 91|见 JSON|
|snow|E2-B|all|6235|113 / 144|140 / 183|
|snow|E2-B|ego_lidar_zero_neighbor_radar|605|19 / 18|见 JSON|
|snow|E2-B|neighbor_lidar/1|4970|110 / 136|见 JSON|
|snow|E2-B|radar_sources/1|3090|23 / 60|见 JSON|
|snow|E2-B|radar_sources/2|2546|90 / 82|见 JSON|
|snow|E1-A|all|6235|89 / 211|188 / 220|
|snow|E1-A|ego_lidar_zero_neighbor_radar|605|11 / 48|见 JSON|
|snow|E1-A|neighbor_lidar/1|4970|84 / 197|见 JSON|
|snow|E1-A|radar_sources/1|3090|31 / 60|见 JSON|
|snow|E1-A|radar_sources/2|2546|55 / 149|见 JSON|
|snow|E2-A|all|6235|81 / 204|163 / 202|
|snow|E2-A|ego_lidar_zero_neighbor_radar|605|12 / 51|见 JSON|
|snow|E2-A|neighbor_lidar/1|4970|81 / 191|见 JSON|
|snow|E2-A|radar_sources/1|3090|24 / 60|见 JSON|
|snow|E2-A|radar_sources/2|2546|57 / 143|见 JSON|

同场景、距离、两类点数和现场及可见车辆数的共同支持比较见下表。数值为右组减左组，以两组较小样本数加权。

| 天气 | 对照 | 共同支持保留 / 原始样本数 | 场景数 | F0 召回差 / 邻车净匹配率差（A−B / C−D） |
|---|---|---|---:|---|
|clean|multiple_vs_one|[937, 1754] / [3090, 2546]|6|+0.0239 / +0.0186 / +0.0128|
|clean|neighbor_vs_ego_single|[172, 140] / [2847, 243]|6|-0.0745 / -0.0278 / -0.0278|
|fog|multiple_vs_one|[582, 876] / [3090, 2546]|6|+0.0309 / -0.0103 / -0.0169|
|fog|neighbor_vs_ego_single|[153, 165] / [2847, 243]|5|-0.0592 / +0.0286 / +0.0143|
|snow|multiple_vs_one|[997, 1661] / [3090, 2546]|6|-0.0554 / +0.0135 / +0.0239|
|snow|neighbor_vs_ego_single|[113, 139] / [2847, 243]|6|-0.2516 / -0.0432 / -0.0483|
