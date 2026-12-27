# 数据与评分

## 原始对话

采用 Maurya 等人 [Unifying AI Tutor Evaluation](https://github.com/kaushal0494/UnifyingAITutorEvaluation) 项目发布的 [MRBench V2](https://github.com/kaushal0494/UnifyingAITutorEvaluation/blob/main/MRBench/MRBench_V2.json)。原始 200 条记录中有 5 个对话 ID 各出现两次。主实验每个 ID 取首次出现的记录，保留 195 条。严格去重实验剔除出现过重复的 ID，保留 190 条。每条使用七个模型来源的候选。原始文件由导入脚本获取，使用前请查阅上游数据说明。

SHA-256 为 `a8792225075533d15c23e1c903d0c649f19708ee93f5c3d8267eaa6ab623aac1`。

## 随仓库保存的实验输入

| 目录 | 题目 | 回复记录数 |
| --- | --- | ---: |
| complement | 40 题，每题普通与互补各一条 | 80 |
| adaptive | 48 题，每题两种策略 | 96 |
| adaptive/guided | 同一批 48 题的引导策略 | 48 |
| increment | 28 题，每题三种策略 | 84 |
| stopping | 40 道合成题，每题三条 | 120 |
| stopping/long | 同一批合成题，放宽输出长度上限 | 120 |

共 548 条记录，跨条件有复用。六组回复和评分用于离线回放，运行复现脚本不会重新请求生成器或重新标注。每个目录中的 responses.jsonl 保存题号、策略、回复、输入和输出 token 数、停止原因及指令摘要。config.json 记录原生成器 Qwen2.5-1.5B-Instruct 量化版本和解码配置。ratings.txt 为评分编码，四个主阶段目录中的 seed.txt 用于恢复打乱后的呈现顺序。请勿按文件行号直接配对。stopping/problems.tsv 保存合成题，increment/training_tags.txt 保存 48 题的增量标签。

## 评分口径

MRBench 原候选使用数据集标注。新增候选采用模型辅助复核，未获得独立教师评审。主分析与统一复核的敏感性分析应分开解读。G 表示正确且可执行，P 表示部分帮助，V 表示空泛或重复，M 表示数学或语境错误，U 表示无法判断。L 表示直接给出最终答案。严格合格要求 G 且无 L，宽松口径另接受无 L 的 P。

带定位标记的阶段中，0、1、2 依次表示未定位或无需定位、仅指出有误、指出错误位置。增量实验再追加一位标签，将当前相关记为 1、新操作记为 2、重复记为 4，按满足的条件求和。例如 G23 表示质量 G、定位 2、增量 3。停止实验只用质量及泄题标记。
