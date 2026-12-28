"""02 的外折权重。独立于原训练记录和研究锁，绝不覆盖已有概率。"""
import numpy as np
import torch
import torchvision

from .core import ALL, NET, P, bind, cohort, digest, fingerprint, read, require, write
from .folds import ARMS, check_scope, plan, rows, tag
from .network import Frozen, fit_pair, infer, init_heads, set_seed, train_all

OUTER = NET / "outer"
REPLAY_TOL = 1e-5


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_pt(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pt.tmp")
    torch.save(payload, temp)
    temp.replace(path)
    return digest(path)


def read_pt(path, stamp):
    require(path.is_file() and digest(path) == stamp, f"{path.name} 缺失或校验失败")
    return torch.load(path, map_location="cpu", weights_only=True)


def train_spec(df):
    return {"plan": plan(df), "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__), "device": device().type}


def checked_plan(df):
    spec = read(NET / "plan.json")
    require(spec["plan"] == plan(df), "02 数据、分折或训练代码不匹配")
    return fingerprint(spec)


def baseline(df, fold):
    require(fold in ALL, "未知留出折")
    scope = ALL - {fold}
    path = NET / f"train_{tag(scope)}.json"
    rec = read(path)
    check_scope(df, scope, rec, checked_plan(df))
    require(rec["seed"] == P["seed"] + int(tag(scope)), "外折种子不匹配")
    return rec


def backbone(df, *, create=False):
    """只共享独立的 ImageNet 冻结主干。不读取全本院训练后的分类头。"""
    run_id = checked_plan(df)
    meta, path = OUTER / "body.json", OUTER / "body.pt"
    if not meta.exists():
        require(create, "缺少冻结主干，请在新版 02 中保存外折权重")
        body = Frozen(pretrained=True)
        write(meta, {"run": run_id, "sha": save_pt(path, body.state_dict())})
    else:
        info = read(meta)
        require(info["run"] == run_id, "主干来源不符")
        body = Frozen(pretrained=False)
        body.load_state_dict(read_pt(path, info["sha"]))
    return body.to(device()).eval()


def fold_meta(df, fold, rec):
    info = read(OUTER / f"fold_{fold}.json")
    source = read(OUTER / "body.json")
    require(info["record"] == fingerprint(rec) and info["body"] == source["sha"]
            and source["run"] == rec["run"] and info["heldout"] == fold,
            "外折权重、主干或预测记录不匹配")
    require(rec["target"] == df.id.iloc[rows(df, {fold})].tolist()
            and set(rec["target"]).isdisjoint(rec["train"]), "患者没有被完整留出")
    return info


def load_head(df, fold, arm):
    require(arm in ARMS, "未知影像分支")
    rec = baseline(df, fold)
    info = fold_meta(df, fold, rec)
    require(info["max_error"][arm] <= REPLAY_TOL,
            f"第 {fold} 折 {arm} 回放概率与旧记录不一致，拒绝将重训权重用于解释旧预测。请另开 run 重训。")
    heads = init_heads(device())
    heads.load_state_dict(read_pt(OUTER / f"fold_{fold}.pt", info["sha"]))
    return heads[arm].eval(), info


def save_outer_folds(*, recover=True):
    """五个四折组合先产出预测和权重，原 train_all 会核验并跳过这些组合。"""
    df, x, m = cohort("home", arrays=True)
    spec = train_spec(df)
    bind(NET / "plan.json", spec)
    body = backbone(df, create=True)
    summary = []
    for fold in sorted(ALL):
        scope = ALL - {fold}
        path = NET / f"train_{tag(scope)}.json"
        meta, weight = OUTER / f"fold_{fold}.json", OUTER / f"fold_{fold}.pt"
        existing = path.exists()
        if existing:
            rec = baseline(df, fold)
            if meta.exists() and weight.exists():
                info = fold_meta(df, fold, rec)
                require(digest(weight) == info["sha"], f"第 {fold} 折权重损坏")
                summary.append({"fold": fold, "source": info["source"], **info["max_error"]})
                continue
            if not recover:
                print(f"第 {fold} 折已有概率，暂不补训权重")
                continue
        else:
            require(not meta.exists(), "外折已有权重记录但原始概率缺失，请核查训练目录")
        tr, te = rows(df, scope), rows(df, {fold})
        seed = P["seed"] + int(tag(scope))
        kind = "replayed" if existing else "original"
        print(f"留出第 {fold} 折，训练 {len(tr)} 人，预测 {len(te)} 人，{kind}", flush=True)
        set_seed(seed)
        heads, loss = fit_pair(body, x, m, tr, df.label.iloc[tr].to_numpy(), device())
        pred = infer(body, heads, x, m, te, device())
        if not existing:
            rec = {"run": fingerprint(spec), "folds": sorted(scope), "train": df.id.iloc[tr].tolist(),
                   "target": df.id.iloc[te].tolist(), "seed": seed, "loss": loss, **pred}
            check_scope(df, scope, rec, fingerprint(spec))
            write(path, rec)
        errors = {arm: float(np.max(np.abs(np.asarray(pred[arm]) - rec[arm]))) for arm in ARMS}
        info = {"record": fingerprint(rec), "heldout": fold, "source": kind, "max_error": errors,
                "body": read(OUTER / "body.json")["sha"], "sha": save_pt(weight, heads.state_dict())}
        write(meta, info)
        summary.append({"fold": fold, "source": kind, **errors})
    for row in summary:
        if max(row[k] for k in ARMS) > REPLAY_TOL:
            print("注意：该折超出回放容差的分支不能解释旧预测", row)
    return summary


def train_with_folds(*, recover=True):
    summary = save_outer_folds(recover=recover)
    result = train_all()
    return result, summary
