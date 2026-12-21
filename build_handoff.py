"""Build a portable, offline reading pack from the already verified experiment."""

import argparse
import html
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from src.common import OUT, ROOT, load, read_table, table


def write(path, s):
    path.write_text(s.strip() + "\n", encoding="utf8")


def pack(folder):
    print("Check written notes against your own timings if you reran the experiments.")
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("Choose a new, empty output folder")
    if folder.with_suffix(".zip").exists():
        raise FileExistsError("Choose a new ZIP name")
    folder.mkdir(exist_ok=True, parents=True)
    files = {
        "01_Data": [
            "data_stats.json",
            "data_manifest.json",
            "splits.csv",
            "token_stats.json",
            "data_examples.csv",
            "corpus_tokens.csv",
            "queries_tokens.csv",
        ],
        "02_Methods": ["run.json"],
        "03_Results": [
            "summary.csv",
            "random_seeds.csv",
            "per_query.csv",
            "paired_test.csv",
            "confidence_intervals.csv",
            "audit.json",
        ],
        "04_Additional_Experiments": [
            "length_groups.csv",
            "efficiency.csv",
            "ablation_dev.csv",
        ],
        "05_Case_Studies": ["cases.csv", "case_passages.csv"],
        "07_Experiment_Notes": ["experiment_log.csv"],
    }
    for name, items in files.items():
        (folder / name).mkdir(exist_ok=True)
        for item in items:
            shutil.copyfile(OUT / item, folder / name / item)
    for key, name in [
        ("02_Methods", "methods"),
        ("05_Case_Studies", "case_notes"),
        ("07_Experiment_Notes", "findings"),
    ]:
        shutil.copyfile(ROOT / f"team_handoff/{name}.md", folder / key / f"{name}.md")
    shutil.copyfile(
        ROOT / "configs/main.json", folder / "02_Methods/experiment_config.json"
    )
    shutil.copytree(ROOT / "figures", folder / "06_Figures", dirs_exist_ok=True)
    shutil.copytree(OUT / "runs", folder / "03_Results/runs", dirs_exist_ok=True)
    stats = load(OUT / "data_stats.json")
    table(
        folder / "01_Data/dataset_statistics.csv",
        [
            dict(
                kind=k,
                **{p: v for p, v in stats[k].items() if p != "characters"},
                **{"chars_" + p: v for p, v in stats[k]["characters"].items()},
            )
            for k in ("queries", "corpus")
        ],
    )
    summary = [r for r in read_table(OUT / "summary.csv") if r["split"] == "test"]
    ci = read_table(OUT / "confidence_intervals.csv")
    rows = ""
    for r, name in zip(summary, ["Random (5 seeds)", "BM25", "E5-small-v2"]):
        cells = ""
        for k, sd in [("ndcg_at_10", "sd_ndcg"), ("recall_at_100", "sd_recall")]:
            err = f" ± {float(r[sd]):.5f}" if r[sd] else ""
            cells += f"<td>{float(r[k]):.5f}{err}</td>"
        rows += f"<tr><th>{name}</th>{cells}</tr>"
    figures = sorted((folder / "06_Figures/png").glob("*.png"))
    gallery = ""
    for im in figures:
        links = " &nbsp; ".join(
            f'<a href="06_Figures/{fmt}/{im.stem}.{fmt}">{fmt.upper()}</a>'
            for fmt in ("png", "svg", "pdf")
        )
        gallery += f'<figure><img src="06_Figures/png/{im.name}" alt="{im.stem}"><figcaption>{links}</figcaption></figure>'
    case_rows = ""
    for r in read_table(OUT / "cases.csv"):
        if r["query_id"] not in {"15", "1074", "9556", "1469", "3932", "6080"}:
            continue
        case_rows += (
            "<tr>"
            + "".join(
                "<td>" + html.escape(r[k]) + "</td>"
                for k in (
                    "query_id",
                    "query",
                    "bm25_positive_ranks",
                    "e5_positive_ranks",
                )
            )
            + "</tr>"
        )

    def notes(name):
        text = (ROOT / f"team_handoff/{name}.md").read_text(encoding="utf8")
        import re

        def simple(line):
            line = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line)
            return html.escape(line.replace(chr(96), "").lstrip("- "))

        return "".join(
            "<p>" + simple(line) + "</p>"
            for line in text.splitlines()
            if line and not line.startswith(("#", "|"))
        )

    page = """<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>FiQA · SI 650 research materials</title><style>
body{font:16px/1.58 system-ui,"Microsoft YaHei",sans-serif;color:#172f44;background:#f6f8fa;margin:0}main{max-width:1060px;margin:auto;padding:42px 4vw}
header{color:#006d60;font-weight:700;letter-spacing:.14em}h1{font-size:clamp(27px,4vw,44px);line-height:1.15;margin:14px 0}h2{margin:36px 0 10px;font-size:22px}
a{color:#09665d;font-weight:600;text-underline-offset:4px}nav{display:flex;gap:20px;flex-wrap:wrap}table{width:100%;background:white;border-collapse:collapse;margin-bottom:14px;font-variant-numeric:tabular-nums}
td,th{text-align:left;padding:10px;border-bottom:1px solid #d3dde1}thead{background:#172f44;color:white}section{overflow:auto}figure{margin:0;background:white;padding:8px;border:1px solid #d9e2e9}
img{width:100%;height:auto}figcaption{text-align:center;font-size:13px}.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,390px),1fr));gap:16px}
details{padding:14px;background:white;margin:10px 0;overflow-wrap:anywhere}summary{cursor:pointer;font-weight:bold}small{color:#425568}p{max-width:92ch}
</style><main><header>SI 650 &nbsp; / &nbsp; FIQA &nbsp; / &nbsp; EXPERIMENTS</header><h1>金融问答检索实验</h1>
<p>主表用 test 的 648 条问题。报告使用 PDF 或 SVG，幻灯片使用 PNG。先讲两种方法的总体差距，再用第 15 和 9556 题解释两者各自的优势。</p>
<nav><a href="#main">主结果</a><a href="#examples">案例</a><a href="#charts">八张图</a><a href="#notes">实验说明</a></nav>
"""
    page += f"""<h2 id="main">测试集结果</h2><section><table><thead><tr><th>方法</th><th>nDCG@10</th><th>Recall@100</th></tr></thead>{rows}</table></section>
<small>Random 给出五个种子的均值与样本标准差。分数范围为 0–1。</small>
<p>按 nDCG@10 逐题比较，E5 在 {ci[0]["e5_wins"]} 题领先，BM25 在 {ci[0]["bm25_wins"]} 题领先，{ci[0]["ties"]} 题持平。E5 的平均提升为 {float(ci[0]["mean_difference"]):.5f}，配对 bootstrap 的 95% 区间为 [{float(ci[0]["ci_low"]):.5f}, {float(ci[0]["ci_high"]):.5f}]。</p>
<nav><a href="03_Results/summary.csv">完整主表</a><a href="03_Results/confidence_intervals.csv">置信区间</a><a href="03_Results/paired_test.csv">逐题对照</a><a href="04_Additional_Experiments/efficiency.csv">速度</a></nav>
<h2 id="examples">六个讨论案例</h2><p>后两列按“文档 ID = 排名”表示。&gt;100 表示未进入前 100 名。未标注的段落不能直接判错。</p>
<section><table><thead><tr><th>ID</th><th>Question</th><th>BM25</th><th>E5</th></tr></thead>{case_rows}</table></section>
<nav><a href="05_Case_Studies/case_notes.md">逐例分析</a><a href="05_Case_Studies/cases.csv">20 个样例</a><a href="05_Case_Studies/case_passages.csv">段落与标注</a></nav>
<h2 id="charts">图表下载</h2><div class="gallery">{gallery}</div>
<h2 id="notes">报告和演示说明</h2><details open><summary>Key findings and limitations</summary>{notes("findings")}</details>
<details><summary>Data and methods</summary>{notes("methods")}</details></main></html>"""
    write(folder / "index.html", page)
    shutil.copyfile(ROOT / "team_handoff/START.md", folder / "00_READ_ME_FIRST.md")
    with ZipFile(folder.with_suffix(".zip"), "w", compression=ZIP_DEFLATED) as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(folder))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "folder", type=Path, nargs="?", default=ROOT.parent / "SI650_Final_Team_Handoff"
    )
    pack(p.parse_args().folder)
