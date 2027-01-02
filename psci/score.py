"""唯一合并外院 MoCA 的步骤。运行前验证预测锁和本地映射清单。"""
import pandas as pd

from .blind import verify_predictions
from .core import (BLIND, CFG, DATA, NAMES, PRIVATE, REPORT, P, bind, digest,
                   fingerprint, read, require, source, write)
from .metrics import summarize


def score_external(*, unblind=False):
    require(unblind is True, "未授权本次揭盲，跳过评分")
    pred = verify_predictions(scoring_copy=True)
    stamp = digest(BLIND / "sealed.json")
    complete = REPORT / "complete.json"
    if complete.exists():
        rec = read(complete)
        require(stamp == rec["seal"], "已有报告与当前预测不同")
        for name, expected in rec["files"].items():
            require(digest(REPORT / name) == expected, "已保存报告发生变化")
        return pd.read_csv(REPORT / "metrics.csv"), pd.read_csv(REPORT / "comparisons.csv")
    key = PRIVATE / "external" / "key.csv"
    require(digest(key) == read(DATA / "external" / "manifest.json")["keys"], "本地编号映射异常")
    mapping = pd.read_csv(key, dtype={"number": str, "id": str})
    require(set(mapping.id) == set(pred.id) and mapping.number.is_unique and mapping.id.is_unique,
            "外院编号映射不匹配")
    cols = ["影像号", "MOCA"]
    outcomes = pd.read_excel(source("external", "excel"), sheet_name=CFG["external"]["sheet"],
                             dtype=object, usecols=lambda c: str(c).strip() in cols)
    outcomes.columns = outcomes.columns.str.strip()
    require(set(outcomes.columns) == set(cols), "外院评分表缺少影像号或 MOCA")
    outcomes["number"] = outcomes["影像号"].astype("string").str.strip().str.replace(
        r"(?i)^MR\s*", "", regex=True).str.replace(r"\.0+$", "", regex=True)
    outcomes = outcomes.loc[outcomes.number.isin(mapping.number), ["number", "MOCA"]]
    joined = mapping.merge(outcomes, on="number", how="left", validate="one_to_one", indicator=True)
    require(joined["_merge"].eq("both").all(), "评分时部分病例找不到对应记录")
    y = pd.to_numeric(joined.MOCA, errors="coerce")
    use = y.between(0, 30).fillna(False)
    require(use.any(), "未匹配到有效结局")
    exclusion = joined.loc[~use, ["id"]].assign(reason="MoCA 缺失或无效")
    target = joined.loc[use, ["id"]].assign(label=(y[use] <= P["cutoff"]).astype(int))
    bind(REPORT / "plan.json", {"seal": stamp, "outcomes": fingerprint(target.to_dict("records"))})
    scored = pred.merge(target, on="id", how="inner", validate="many_to_one")
    require(len(scored) == len(NAMES) * len(target), "模型评分分母不一致")
    exclusion.to_csv(REPORT / "missing_outcomes.csv", index=False)
    scored.to_csv(REPORT / "predictions.csv", index=False)
    result = summarize(scored, REPORT, external=True)
    write(complete, {"seal": stamp, "matched": len(mapping), "scored": len(target),
                     "omitted": len(exclusion), "files": {p.name: digest(p) for p in REPORT.glob("*.csv")}})
    print(f"匹配 {len(mapping)} 例，有效结局 {len(target)} 例，未评分 {len(exclusion)} 例。")
    return result
