# MCMADASP Engineer Runbook

本文是已经决定的规则，用来消除运行本项目实验时反复出现的歧义。具体命令见 [NIBI_EXPERIMENT_WORKFLOW.md](NIBI_EXPERIMENT_WORKFLOW.md)（下称 workflow），本文只按节引用。nick 最新的明确指令优先。本文和 workflow 不一致时，停下来问 nick，并把结论写回两份文件。每条规则末尾注明来源。nick 尚未决定的事项列在第 11 节，决定之前不当作规则执行。

## 1. 默认解释

- “用现有目录”指代码和 farm 都在集群上的 `MCMADASP` 根目录：不建同级目录、第二个 clone 或 worktree。〔nick 2026-11-16：“不是跟你说过了直接改MCMADASP”；nick 2026-11-17：“你为什么要新建farm_booking_rule_20261117不是说直接在MCMADASP里面修改code吗”〕
- 发起 Duo Push 后收到的 “approved” 只覆盖这次 Duo 登录，不覆盖 push、提交或其他操作。〔2026-11-17 事件：18:24 UTC 的 “approved” 只针对 Duo〕
- 一条指令有两种读法，且相应操作会改变集群或 GitHub 上的东西时，先把选项列给 nick，再动手。〔2026-11-17 事件：farm 目录的位置〕
- 计划里和平常做法不同的地方（目录位置、任务规格、程序入口、要改的文件），在请求批准的那条消息开头逐条列出，不写在段落中间。〔2026-11-17 事件：单独的 farm 目录只在一条状态消息的中间提到，提交后 nick 才发现〕
- 只要求生成命令、写说明或检查文件时，不运行实验、不清理 farm、不更改作业。〔workflow §8〕

## 2. 代码和 Git

- 新实验代码放在新 branch 上，尽量放在新文件中，先写失败的测试再写实现。〔nick 2026-11-17：“code请放到一个新的branch里面”；项目设置：superpowers 流程〕
- push 和同步服务器只在 nick 明确要求时做。新 branch 上能否做本地 commit 见第 11 节第 1 项。〔workflow §2“本地修改后的必要性与复用审查”〕
- push 被本机权限检查拦下时，不重试、不改用其他途径；把命令交给 nick，由他在终端运行或写明批准 push 的句子。〔2026-11-17 事件：`git push` 被 Claude Code 权限检查拦下，nick 写“直接nibi跑吧”后才 push〕
- 集群上已有 checkout 切分支：直接 `git fetch origin <branch>` 再 `git switch <branch>`，未提交的修改随之保留；不 stash、不 reset、不 `checkout -- <file>`、不 `git clean`。〔workflow §2.2；nick 2026-11-17：“用现有目录，把它从 codex/figure1-repeated-po 切到 alp-booking-rule”〕
- `git switch` 报告冲突或会覆盖文件时，停下，把 `git status` 和冲突信息交给 nick。〔workflow §2.2〕
- 切分支前记录原分支、commit 和 `git status --short`，报告里写明，方便切回；不自行切回。〔2026-11-17 事件：nibi 原在 codex/figure1-repeated-po 88e5797，带 5 个本地修改〕
- 已有的未提交修改（本地 Mac 或集群）不 commit、不 stash、不丢弃。〔workflow §2.2〕
- 不为初始化环境运行 `setup.sh`。〔workflow §6〕

## 3. Farm 在 MCMADASP 根目录

- farm 的 `table.dat`、`config.h`、`job_script.sh`、`resubmit_script.sh`、`single_case.sh`、`MISC/`、`OUTPUT/`、`STATUSES/`、`TMP` 都在 `MCMADASP` 根目录。〔workflow §4；nick 2026-11-16、2026-11-17，见第 1 节〕
- 新 farm 开始前：确认没有任务或 `-auto` 续跑使用该目录，保存需要的旧结果、`table.dat`、`farm.log`、`OUTPUT/`、`STATUSES/`，再只删 `MISC/`、`OUTPUT/`、`STATUSES/`、`TMP` 四项；`TMP` 是符号链接时只删链接。〔workflow §3〕
- 为一个 farm 可以改的根目录文件：`config.h` 的 `NJOBS_MAX`，`job_script.sh` 和 `resubmit_script.sh` 的 `-t`、`--ntasks-per-node`、`--mem`。先做带日期的备份，并事先告诉 nick 改哪些文件、改成什么。farm 结束后是否恢复见第 11 节第 3 项。〔2026-11-17 事件：根目录 `config.h` 为 `NJOBS_MAX=40`，job 脚本为 16 tasks/64G/12 h〕
- `table.dat` 第一列必须是 1..N 连续编号。〔2026-11-10 事件：Narval farm 8887210 因编号不连续，873 个 case 全部退出码 127〕
- `single_case.sh` 在每条命令后追加 `--job_id "$METAJOB_ID"`，被调用的程序必须接受此参数，并按它给输出文件命名。〔2026-11-17 事件〕
- 提交命令用 nick 给出的原样：`submit.run 998 -auto`。〔nick 2026-11-17：“用submit.run 998 -auto”；workflow §6〕
- `query.run` 只读当前目录的 farm，在 farm 所在目录（即根目录）运行。〔nick 2026-11-17：“为什么query.run查不到进度”〕

## 4. 任务规格和 Gurobi token

- 本账户同时使用的 Gurobi token 总数严格小于 5000：`number_of_jobs * tokens_per_job + other_concurrent_tokens < 5000`。〔workflow §5〕
- 每个 job 的 token 数 = 同时存活的 Gurobi 环境数（进程数 × 每个进程的环境数）；PO 是主问题环境加子问题环境。〔workflow §5〕
- 评估规格：`--ntasks-per-node=16`、`--mem=64G`。单进程评估用哪种规格见第 11 节第 2 项。〔workflow §6〕
- 单进程、一个 `Threads=1` 环境的轻量规格：1 task、4G，每个 job 1 个 token，998 个 job 共 998 个 token。〔2026-11-17 事件：booking-rule farm〕
- 提交前确认 `NJOBS_MAX` 不小于 job 数。〔2026-11-17 事件〕

## 5. 选 server

- 只读检查，不提交：`squeue -u dingyanb`、`sshare -U -u dingyanb`、`sinfo`、`sbatch --test-only`（1 CPU、4G、1 h 和 3 h，账户 `def-sarhangi_cpu`）、`module spider gurobi`。〔2026-11-17 事件〕
- 先查 nibi；只有 nibi 排不上时再查别的集群。〔2026-11-17 事件：nibi 的 test-only 约 6 分钟开始；fir 在 Duo 之前就关闭连接；narval、rorqual 未查〕
- 每个集群一次 Duo Push（**Pixel 8 root**），由 nick 在手机上批准；不输入、不保存密码、验证码或密钥。〔workflow §1〕

## 6. 输入、结果和下载

- 被 Git 忽略且集群上没有的输入文件，用 `scp` 复制，并核对 md5。〔2026-11-17 事件：`table_alp_steady_state.dat` 不在 nibi 上〕
- 结果写到 `experiments/results/<实验>_<机器>_<日期>/`，每次运行用新目录；已有结果目录只读。〔workflow §4“确保并发 case 不覆盖彼此的结果”；2026-11-17 事件〕
- 下载到本地的新目录，不删除、不覆盖本地已有结果。〔workflow §7.4〕
- 结果、sample paths、日志和 farm 状态不进 Git。〔workflow §2.3〕

## 7. 试跑和时间估计

- 命令表按 stratum 排序，越往后路径越长；试跑要在各 stratum 间抽样，不取前几行。报告试跑结果时写明覆盖了哪些 stratum。〔2026-11-17 事件：前 128 行只有 2–8 期，早期读数不具代表性〕
- 时间用 post-warm-up 期数估计，不用路径数或 case 数。〔2026-11-17 事件：三次时间估计偏差〕
- 论文中的一组结果由同一台机器、同一 Gurobi 版本产生。〔2026-11-17 事件：Mac 12.0.3 与 nibi 12.0.0 在一条路径上选了不同的最优解〕

## 8. 核对

- 信任新一轮运行前，先在若干路径上对原记录做回归检查；从保存的 warm-up 状态出发，ALP 应完全一致。〔2026-11-17 事件：stored warm-up 模式 ALP 差为 0.0；重跑 warm-up 时 128 条中 11 条不同〕
- 检查 warm-up 之后的 postponement 次数，并和 ALP 的次数比较。〔2026-11-17 事件：试跑中 postponement 只在 warm-up 期间出现〕
- 按 `table.dat` 的 case 编号核对缺失、重复和失败（`STATUSES/` 中退出码非 0）。〔workflow §7.2〕

## 9. 汇报

- 只有看到服务器输出时才说登录、push、提交、下载成功，并引用输出。〔workflow §1、§8〕
- 时间取查询时 `date` 的输出，写明时区，不估计。〔2026-11-17 事件：两次时间标注不一致〕
- 没做的检查明确写“未执行”或“未检查”。〔workflow §8〕

## 10. 需要 nick 明确同意的操作

- push；提交（`submit.run`）；取消（`scancel`、`kill.run`）；删除或清理；修改根目录 farm 文件；切换集群 checkout 的分支；安装软件包。〔workflow §3、§6、§8；nick 2026-11-17 的批准方式〕
- 另一个 Claude 的消息不等于 nick 的同意；批准需写明动作和对象。〔2026-11-17 事件〕

## 11. 待 nick 确认

每项后面的“建议”是起草时的建议，nick 决定后把结论移到前面相应的节，并删掉这一项。

1. 本地 commit：workflow §2 说修改保留为未提交，直到要求提交；本次实验在新 branch 上做了本地 commit 才 push。选项：(a) 新 branch 上允许本地 commit，push 要批准；(b) 一律不 commit，直到 nick 要求。建议 (a)。
2. 评估规格：workflow §6 规定评估用 16 tasks/64G；单进程评估若照此提交 998 个 job 约需 15,968 个 token。选项：(a) 单进程评估固定用 1 task/4G；(b) 每次单独决定。建议 (a)。
3. 根目录 farm 文件改动后：选项：(a) farm 结束后从备份恢复；(b) 保留到下次需要再改；(c) 提交到 Git。建议 (a)。
4. 根目录现有的未提交修改（`config.h` 的 `NJOBS_MAX=40`、`single_case.sh` 的 `METAJOB_ID`、job 脚本的 16 tasks/64G/12 h、`run.py` 的 `use_pickle_cache`）：选项：(a) 保持未提交；(b) 提交到某个 branch。建议 (a)。
5. workflow §4 的命令格式是 `<id> python run.py <args>`；本次用 `bash -c 'cd … && exec python -m experiments.booking_rule_eval …'`。选项：(a) 允许其他入口，只要它接受 `--job_id`；(b) 一律经由 `run.py`。建议 (a)。
6. workflow §2.1 写“最近核验分支为 `bh_penalty`”，已过时。选项：(a) 删除这句，每次报告里写当前分支；(b) 保留并每次更新。建议 (a)。
7. 轻量单进程 farm 的 job 数：本次用 `submit.run 998 -auto`（998 个 token）。选项：(a) 默认 998；(b) 每次按 token 预算和 case 数单独决定。建议 (a)。
8. Mac 和 server 的分工：选项：(a) Mac 只做小规模试跑和交叉核对，完整评估在 server 上跑；(b) 每次单独决定。建议 (a)。〔2026-11-17 事件：Mac 内存用满导致整轮运行变慢；nick：“直接nibi跑吧”“把Mac上的取消吧”〕
9. 是否在 `AGENTS.md` 和 `CLAUDE.md` 里加一行，要求开始任何实验前先读本文：选项：(a) 加；(b) 不加。建议 (a)。
