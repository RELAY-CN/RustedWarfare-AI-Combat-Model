# Rusted Warfare 小型战斗策略

在 PC 1.15 上训练与评测 CPU 战斗策略，默认挑战原版最高难度 3。Flex 使用地形、图鉴、可见敌军和本方经济调度生产、进攻、回防和维修。`model/policy.npz` 是随仓库提供的行为克隆基线。单机开局会替换当前战局，请使用专门的游戏副本。

![Tornado eye 实机训练窗口，显示模拟 tick、攻击命令、资金、每秒收入和北京时间](docs/images/flex-tornado.png)

## 运行

使用 PowerShell 7。在同级 [RustedWarfare-For-AI-Agent](https://github.com/RELAY-CN/RustedWarfare-For-AI-Agent) 仓按 README 构建并启动宿主，使用包含 Framework API `91ffd7f` 的游戏包。生存波次需要支持模型接管后查询 `units` 的宿主，实测 Agent `7e6ae70`。启动前设置 `$env:JDK_JAVA_OPTIONS = '-Drw.fullMap=true'` 可在游戏窗口查看整张地图，模型按席位视野决策。每个宿主使用单独的游戏副本和端口，同时只接受一个控制连接。模型进程使用 Python 3.10+ 和 NumPy，实测 Python 3.13.9、NumPy 2.4.6。

在模型仓打开第二个终端。将宿主生成的令牌复制到剪贴板后执行下列命令，端口与宿主保持一致。

```powershell
$env:RW_AGENT_TOKEN = (Get-Clipboard -Raw).Trim()
$env:RW_AGENT_PORT = '43980'
$env:PYTHONPATH = (Resolve-Path ../RustedWarfare-For-AI-Agent/src).Path
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
python -m pip install numpy pytest
python battle.py --modes 1v1 --difficulty -2 --verbose
```

```powershell
# 默认跑六种赛制，每局上限 90000 tick，单机每 300 tick 做一轮决策
python battle.py
python battle.py --modes 5v5 9v1
python battle.py --modes 1v1 --map 'Ice Island' --ticks 42000
```

`9v1` 表示九名原版电脑对一名模型。遭遇战地图的出生点须足够。5v5 各席位共享权重，各自维护基地、矿点、敌方目标和出击时间。`accepted` 是原生命令队列接收数量，建造仍受地形、资金、单位存活等条件限制。`timeout` 表示达到指定观察上限时游戏仍在进行。

## Flex 全图评测

从 [Releases](https://github.com/RELAY-CN/RustedWarfare-AI-Combat-Model/releases) 下载同版本的 `.npy` 和 `.json`，都放入 `model/`。标题和 JSON 的 `version` 使用北京时间 `YYYY-MM-DD_HH:MM:SS_训练提交短哈希`，文件名和 Git 标签将冒号换成连字符。JSON 的 `commit` 是训练提交，复测使用的源码版本见对应记录。

```powershell
# 用发布清单核对同名权重，指定本次要评测的版本
$manifest = Get-Content -Raw -LiteralPath 'model/2027-01-01_20-54-59_58b948f.json' | ConvertFrom-Json
$weights = Join-Path 'model' $manifest.filename
if ((Get-FileHash -LiteralPath $weights -Algorithm SHA256).Hash -ne $manifest.sha256) { throw '权重与清单不符' }
python battle.py --tactics flex --weights $weights --modes 1v1 --map 'Tornado eye' --ticks 280000
python battle.py --tactics flex --weights $weights --modes survival --map '[o1]Surrounded' --ticks 180000
python battle.py --tactics flex --weights $weights --modes skirmish survival challenge campaign --ticks 180000 | Tee-Object -FilePath model/full-eval.jsonl
```

原版宿主列出 48 张遭遇战、5 张生存、7 张挑战和 10 张战役。`skirmish` 逐图跑 1v1，其他三种模式使用关卡原有席位。`--map` 在所选模式内按地图 ID 子串匹配，省略时遍历该模式。每局标准输出一行 JSON，含 `scenario`、`opponents`、`result`、`tick` 和战术权重的 `sha256`。生存关的 `wave` 是终局或观察上限时引擎显示的波次。普通版和经典版 Surrounded 使用不同的波次规则。

## 联机

在游戏窗口加入房间并开局，再执行下列命令。也可用 Agent 的 `map-model-room` 建房和加入。使用脚本前需断开占用宿主连接的 MCP 客户端。

```powershell
python battle.py --live --ticks 36000
```

联网只控制本机席位，每轮读取自然推进的游戏时钟，所有模型命令均使用 `ticks=0`。`--ticks` 在这里仅限制脚本观察时长。按 Ctrl+C 退出时关闭连接，游戏继续运行。时钟连续停滞超过 60 秒时脚本报错退出。

## 训练和验证

```powershell
python network.py economy.jsonl.gz --epochs 100 --output retrained.npz
python battle.py --weights retrained.npz --modes 1v1
python battle.py --collect new.jsonl --difficulty 3
python network.py new.jsonl --output next.npz
python -m pytest -q
```

`--collect` 在实机上执行 `commander.teacher`，每局结束追加一行。训练文件含每局报告和特征、动作标签，按完整对局划分训练、验证和测试集。训练对手为原版 AI，标签来自己方规则教师。推理时神经网络在合法动作中选择生产、建造、升级、侦察、集火或防守，Commander 负责空间选址、编队和命令转换。当前主要使用空军，地面防御、攻坚和长局经济仍较弱。

行为克隆网络为 42 → 96 → 64 → 17 的两隐藏层 ReLU 策略，共 11,441 个可训练参数。输入含 6 个角色、19 个状态量及 17 个合法动作位。采用 Adam 和掩码交叉熵，批量 128，默认初始权重种子 `2637517675`，对局切分种子 `42`。使用 `--protocol` 可以对固定切分运行五个初始化种子。原始基线的训练集动作匹配率为 99.79%，胜负另看实机结果。

设计参考了 RTS 智能体中的结构化观察、模仿学习和动作约束。相关项目与资料见 [IronZero](https://github.com/zp-home/ironzero)、[RW-Intel](https://github.com/h4ribote/RW-Intel)、[AlphaStar](https://doi.org/10.1038/s41586-019-1724-z) 和 [PySC2](https://github.com/google-deepmind/pysc2)。

## 实机记录

| 原版难度 3 | 地图 | 终局 tick | 接收命令 | 结果 |
| --- | --- | ---: | ---: | --- |
| 1v1 | Fire Bridge | 37423 | 132 | 负 |
| 2v2 | Desert | 32509 | 160 | 负 |
| 3v3 | Crossing | 39628 | 359 | 负 |
| 4v4 | Interlocked | 30367 | 406 | 负 |
| 5v5 | Crossing Large | 51094 | 2747 | 负 |
| 9v1 | Wetlands | 17893 | 33 | 负 |

`evaluation.jsonl` 保存上述六局。`holdout.jsonl` 是训练样本之外六张双人地图的难度 3 结果，六局均败。`ladder.jsonl` 是 Fire Bridge 不同难度单次试跑，-2 获胜，-1 在 120000 tick 超时，0、1、2、3 均告负。`live.jsonl` 记录同机双客户端私有房间内两次限时接管，第二次观察到三架作战飞机。联机未对公网进行测试。

## 最高难度战术获胜（Nuclear war）

`tactical_port.py` 是双港地堡战术变体，`policy-port.npy` 为对应的 299 参数权重（sha256 `1b0687b9…`）。在原版 1.15、难度 3、Nuclear war（4p）1v1 地图上用 `battle.py` 独立进程实机取得引擎 `victory`，记录见 `tactical-port.jsonl`。该战术先造双陆厂抢矿、工程车前出建炮塔与机场，在有 3 座核井和 46,000 资金后造实验陆厂出 `fireBee` 与 `experimentalHoverTank`，其余空军为 `bomber` 与 `heavyInterceptor`。

```powershell
python battle.py --weights policy-port.npy --tactics port --modes 1v1 --map 'Nuclear war' --ticks 240000 --difficulty 3
```

6 次实机中 3 胜 1 负 2 超时，胜负受开局随机与敌方实验单位影响，尚不稳定。

## 实机战术训练（实验）

`evolve.py` 在专用单机宿主上以难度 3 训练策略。`--tactics flex` 创建 40 → 128 → 64 → 32 → 14 的 16,046 参数网络，也可用 `--resume` 续训 3,158 参数旧版。默认 `main` 和 `port` 使用 299 参数网络，兼容 263 参数权重。输入包括地形、资金、矿区发展、兵力和可见威胁，Flex 的输出调节出击规模、驻防、工厂数量、科技、升级、护航、轰炸、经济和齐射等决策。`--tune` 只扰动指定输出的偏置，省略时扰动所有层。

每代在同一张图评估 6 组权重，首局保留当前中心作对照，最高分两组的均值作为下一代中心。遭遇战、战役和挑战优先按引擎胜负选优，次级奖励来自连续可见的敌军掉血、建筑损伤和前线会合。掉血可能来自友军。生存关优先按波次选优，同波再比较存活时间。每代按 `--modes` 或重复的 `--map` 轮换，脚本关卡训练需明确指定地图。

`tactical.py` 每 360 tick 调度编队。基地 600 范围内有至少八个可达矿点时，集结至网络指定规模，部署后 32400 tick 放宽门槛。跨海时只计能抵达目标的兵力，放宽后仍需至少三支单位且达到目标的四分之一。本岛坦克和火炮留守正面与矿区，已空投到对岸的坦克参战。富矿图前出兵力跌破目标四分之一时回撤补充，14400 tick 后放宽门槛。其他地图轻兵速攻至 6300 tick，第 14400 tick 起有可用兵力即出击。

矿点附近 360 范围内发现敌人时暂停派工 3600 tick。首帧通过 `map-model-act` 请求静态地形，按出生点陆路连通性选矿，用 5×5 格筛选建筑和空投位置，船厂最多尝试 30 个近岸水域位置。旧宿主缺地形时沿用原选址方式。有船厂时重型悬浮坦克配合舰艇渡水，战机掩护推进中的舰艇。领舰连续 1080 tick 未离开原位置 100 个距离单位时，战机继续向进攻目标飞行。

有地形数据时，工程车会考虑距基地 1150 以内陆路可达的侧矿。普通地图的陆厂持续补兵至 13500 tick 再考虑升级。首个进攻点有陆路时每两辆轻坦配一门火炮，隔水时造悬浮坦克。以基地朝向地图中心为正面，陆厂和机场优先横排，间距 80，陆厂下方留出出兵通道。核井、反核井和能源厂优先放在基地后方，空间不足时可向两侧扩展。建造候选格充足时为两座井预留位置，后排无地时暂停留款 2400 tick。富矿区的防御设施交替覆盖正面和矿区外缘。

富矿地图有十座三级矿或当轮剩余资金达到 5000 时才扩建工厂，机场上限六座。工程车在途时预扣建筑报价，核井与反核井分别按 45000 和 15000 留款，空井分别预留 11000 和 4000 备弹。敌军进入基地 320 范围时解除储备。无人机独立巡查路线，侦察到的远处建筑、核井和反核井保留 10800 tick，部队抵达后按当前视野刷新。无人机和运输机下单间隔分别至少为 5400 和 7200 tick。运输机装载轻坦后避开可见防空选点，卸载后返航。核井从可见及记忆中的建筑选点，避开已知反核覆盖和观测到的己方、友方单位。反核井自动备弹。`decisions` 记录指令，`confirmed` 按观测记录装载、同一乘员落地和弹药减少。库存变化无法确认伤害或拦截结果。

`first_push` 记录每个席位首次进入进攻状态的 tick。`front` 按军种统计进攻时距离基地超过 650 的调度次数。`joint_steps` 只在同一席位三军均已前出，且同一艘舰艇周围 360 内同时有地面单位和飞机时计数，每席位每轮最多一次。该指标衡量空间会合，实际战果另看 `building_damage` 和 `result`。

```powershell
python evolve.py runs/first --map 'Nuclear war' --generations 3
python evolve.py runs/second --resume runs/first/elite-0.npy --seed 103 --modes 1v1 2v2 3v3 4v4 5v5 9v1
python battle.py --weights runs/first/elite-0.npy --modes 1v1 --map 'Nuclear war' --ticks 180000
python evolve.py runs/coast --tactics flex --resume $weights --map 'Tornado eye' --map 'Nuclear war' --generations 2 --ticks 275000
python evolve.py runs/hold --tactics flex --resume $weights --modes survival --map 'Single Passage' --map 'Cornered Stronghold' --generations 2 --tune guard defense economy
```

每次使用新目录，示例中的 `runs/coast` 落在 `model/runs/coast/`。`run.json` 记录北京时间、训练提交、种子、父权重摘要和参数。`games.jsonl` 逐局记录实际难度、席位、指令和终局。`代号-序号.npy` 是实际参赛权重，`elite-代号.npy` 是两份权重的均值。训练跑完指定代数，独立复测时按胜局的 `policy` 选择候选文件，使用同一 `--tactics`。联机可用 `python battle.py --live --tactics flex --weights $weights`。
