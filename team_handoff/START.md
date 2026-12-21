# SI 650 FiQA 团队材料

解压整个 ZIP，双击 **index.html**。所有表和图片都在本地，不需要 Python 或登录。用 GitHub 浏览时，结果在 final/ 下，图在 figures/ 下。

## 报告同学

1. Data 用 01_Data 的 splits.csv、dataset_statistics.csv、token_stats.json 和 data_examples.csv。词数和 E5 的 token 数是两个口径。
2. Methods 用 02_Methods 的 methods.md、experiment_config.json 和 01_pipeline。图中三路共用全库与评估。写明进展版沿用的预处理与早期设想的区别。
3. Results 主表只取 03_Results/summary.csv 的 test 三行。Random 报五次均值和样本标准差。置信区间来自 confidence_intervals.csv，针对配对差值。
4. Discussion 用 05_Case_Studies/case_notes.md 的六例。cases.csv 含 20 个问题，case_passages.csv 包括前十及相关段落节选。材料中的解释是可能原因，不能据此推断全库因果。
5. Other Things We Tried 可写固定 39 词表的 dev 消融。查询长度分组、效率和消融表都在 04_Additional_Experiments 下。不要把 dev 消融写成 test 提升。
6. 07_Experiment_Notes/findings.md 给出主要发现和局限。实验日志记录运行次序和每次检索耗时。方法引用、文献、分工和课程要求的 AI 使用说明按实际情况核对。

## Slides 同学

建议五页。第一张用真实问题 15 引出检索需求，第二张用图 02 说明数据，第三张用图 01 说明流程，第四张用图 03 和问题 15 对照 9556，第五张讲局限和下一步。图 05 可以替换一张细节图。PNG 可直接插入，报告建议用 PDF，修改文字可用 SVG。图中没有金融建议。

## 数字与复核

分数使用 0 到 1。0.12551 是 nDCG 的绝对差，不要直接写成相对提升 12.551%。排名从 1 开始，>100 表示没进入保存范围，不能当作第 101 名。未标注段落按指标计零，不代表人工确认错误。所有表都以字符串 ID 连接。原始排名按 split 与方法压缩在 03_Results/runs 下，每题的 results 数组按名次排列，每项为文档 ID 和分数。

此包用于组内撰写和核对。提交代码用独立的 code.zip。报告和视频仍需按课程要求完成。
