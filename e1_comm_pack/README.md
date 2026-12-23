# E1 变体 B：可交换辐射域【极限控制】（commuting radiometric limit control）

本包是 E1 v2（已冻结）的**补充判别实验**，只新增、不改动任何既有数据/代码/权重/结果。

## 1. 它回答什么、不回答什么（变量定性，务必准确）

变体 B 相对朴素 lr/rl 管线**同时改了两样东西**：

1. 相机响应：gamma LUT（非线性）→ 对总入射辐射统一施加的**线性曝光增益 g**；
2. 雨模型：画上去的恒定灰线(200) → 辐射域**加性散射** `A·cover`，`A=200`（与朴素雨纹灰度一致），uint8 clip 截断策略与主实验一致。

因此它**不是单一变量对照**，而是「线性曝光＋辐射域加雨」的**可交换极限控制**，只证明：
在这个物理极限下两种施加顺序是同一表达式、顺序无意义。

- **B 管**：线性相机下顺序无意义（可交换极限）。
- **near 家族管**：非线性相机下「雨纹是否经过暗化响应」这一**单一变量**（near 雨纹绕过响应 vs rl 雨纹经过响应）。

二者各管一段，不可互相替代。

## 2. 判据分级（关键）

- **E_comm ≡ 0 是乘法分配律恒等式，不可能失败，不是判据**：
  `g·(I+A·c)=g·I+g·A·c`，两顺序 float 域 bit-identical。脚本仍计算并报告 E_comm 的
  i.i.d. 与 block 分布，但仅作为**渲染/推理管线完整性自检**，不得据此“证明”结论。
- **唯一可失败判据（仅 L2）——剂量曲线落点检验**：
  1. 从 `e1_comm_manifest.json` 读 B 在 L2 的**实测**有效雨纹亮度 `v_B`（同 n_sanity=40 口径）与饱和度；
  2. 从主实验 `e1_render_manifest.json` 读剂量曲线 8 点实测雨纹亮度 `x_k`
     （a06 / near / a05 / a07 / rl / a08 / lr / a09，约 131→205）；
  3. 每一轮**同图配对**重采样（B 与 8 点共享同一批 548 源图、同 `seed=42`；block 轮共享同一批序列簇），
     在该轮 `(x_k, mAP_k)` 上对 `v_B` 做分段线性插值得 `pred(b)`，残差 `resid(b)=mAP_B(b)-pred(b)`；
  4. 裁定（i.i.d. 与 76 簇 block **同时**满足，效应量门槛 **δ=0.005 mAP**）：
     - 两残差 95%CI **都含 0 且 |点估计|≤δ** → `SUPPORT_DOSE_SUFFICIENT`
       （“有效雨纹亮度是充分统计量”由相关性升级为构造性支持）；
     - 两 CI 都含 0 但某 |点估计|>δ → `WEAK_SUPPORT`（报告残差与 CI 宽度，不强行支持）；
     - 任一 CI 不含 0 → `DOSE_CURVE_LIMITED`。方向按 mAP 口径预写（mAP 越高损伤越轻，
       resid=mAP_B−pred）：**resid<0＝B 在同等平均雨纹亮度下更伤**（加性空间分布/饱和更具
       破坏性）；resid>0＝B 更温和。
  5. **`v_B` 超出剂量 x 范围 → `OUT_OF_RANGE`，启用与最亮剂量点 a09 的同图配对单侧降级**
     （不是“不给结论”）：`diff=mAP_B−mAP_a09`（<0＝B 更伤）；i.i.d. 与 block CI 上界均
     <0 → `STRONGER_SATURATION`（加性/饱和同等亮度更强，剂量结论需按形态修正）；下界均
     >0 → `NO_EXTRA_HARM`（可测范围内无额外损伤，结论限定）；否则 `INCONCLUSIVE`。
- L1/L3：只做 E_comm 恒等式自检与只读的朴素 E0 点估计并列（剂量曲线仅 L2 有）。
- **p 值口径（全文统一）**：区间为双侧 95% 百分位 CI；显著性用方向一致的**单侧配对**
  bootstrap p=**(1+#)/(B+1)**，最小正值 1/1001≈0.001，写 **p≤0.001**。E_comm 因两臂同一
  数组，CI 应为 [0,0]、p=1。

## 3. 加性饱和与高饱和剔除敏感性（事先写明）

`I+A·cover` 在亮背景顶到 255，A=200 时亮路面可能大面积饱和。有效雨纹亮度**一律实测**，
不用 `g·A` 推算；sanity 报告前 40 与全 548 的雨纹 `==255` 比例，以及每图饱和比例
`per_image_sat`、每图雨纹亮度 `per_image_streak`。饱和是加性模型真实物理后果。

**高饱和剔除敏感性（修正一处方向偏差）**：按 L2 B 图“单图雨纹饱和比例 >20%”剔除源图后，
keep 子集上 B 的真实雨纹亮度更低，插值**必须改用 keep 自己的实测亮度**
`vB_keep = mean(per_image_streak[keep])`；若仍用偏高的全集 v_B，会预测出更大损伤、使残差
系统性偏正、人为偏向“B 更温和”。剂量点 x **沿用全集**：rl/lr 雨纹亮度按构造与图像背景
严格无关（draw_rain 恒定 200、rl 为其经统一 gamma 的固定值），near 高 α 点仅含小权重背景
项（α≥.6）、子集差异可忽略且剂量点本身不顶饱和。B 与 8 剂量点在同一 keep 子集、重建序列
簇后重算 i.i.d.+block 残差；无高饱和图则注明不触发。正文须声明 v_B 是含饱和的均值汇总。

## 4. g 标定（看检测前、仅像素）

`g_lv = mean(gamma_lv(I)) / mean(I)`（548 图 pooled，唯一准则＝均值匹配）。`g<1` 且
`I∈[0,255]` 无截断，均值严格 `g·mean(I)`，闭式成立。**只匹配一阶均值，不复刻 gamma 非线性**
（方法部分写明）。

## 5. 隔离与复现

- 只读：`/root/autodl-tmp/VisDrone-C`、`utils/`、`configs/`、`e1_phys_pack/`、
  `outputs/e1_phys_v2/`、所有权重。
- 新增图像：`/root/autodl-tmp/VisDrone-C-E1-v2/e1_comm_{rl,lr}_L{1,2,3}/`（GT 只读软链，
  雨线几何复用 `e1_render.rain_cover` 与同一 `SEED_BASE=20261011`，与剂量点共享源图与 cover 种子）。
- 新增结果：`~/antiuav_robustness/outputs/e1_comm/`（detections / *_results.json /
  e1_comm_bootstrap.{json,csv} / e1_comm_summary.txt / tmp / val_labels）。
- 脚本：`e1_comm_pack/`（e1_render_comm.py、e1_eval_comm.py、e1_comm_bootstrap.py、run_e1_comm.sh）。

## 6. 运行

```bash
cd ~/antiuav_robustness
unzip -o e1_comm_pack.zip -d e1_comm_pack
sed -i 's/\r$//' e1_comm_pack/*.sh
python3 -m py_compile e1_comm_pack/*.py && echo "语法 OK"
nohup bash e1_comm_pack/run_e1_comm.sh > e1_comm.log 2>&1 < /dev/null &
tail -f e1_comm.log      # 末尾出现 COMM_ALL_FINISH 即完成
```

渲染为 CPU（几分钟）；四模型推理 GPU（每模型 6 条件，约数分钟）；bootstrap 纯 CPU。

## 7. 预期与核对（不是结论，是验收点）

- 渲染 selfcheck：两顺序落盘同一数组（`pair_maxdiff=0`），独立舍入臂打印 `indep_maxdiff≤1`
  （只报告不报错）；逐条件打印实测雨纹亮度 v_B、前40/全548 饱和度、背景、全图均值；
  manifest 落 `per_image_sat` 与 `per_image_streak`。
- E_comm：iid 与 block 的点估计与 CI 应为 **[0,0]、p=1**（恒等式自检，非判据）。
- 剂量落点：四模型残差 CI 是否跨 0 由数据决定，**可能失败**（SUPPORT/WEAK_SUPPORT/LIMITED/
  OUT_OF_RANGE 三类降级之一），这正是它配作预注册判据的原因；残差方向按 §2 的 mAP 口径解读。
- 高饱和敏感性：触发时确认插值用的是 `vB_keep`（summary 打印），而非全集 v_B。
- 所有结论以 `outputs/e1_comm/e1_comm_summary.txt` 与 json 为准，不凭点估计口头推断。
