"""双中心研究，训练集只取本院。"""

from pathlib import Path


def _use_existing_paths():
    """兼容升级前算力机上未被 Git 移动的结果和本机配置，不改写原研究模块及其指纹。"""
    root = Path(__file__).resolve().parents[1]
    old = root / "M1_M8"
    if not old.is_dir():
        return
    from . import core

    if not (root / "local.json").exists() and (old / "local.json").is_file():
        for site, paths in core.read(old / "local.json").items():
            core.require(site in ("home", "external") and set(paths) <= {"patients_root", "excel"},
                         "旧 local.json 仅支持两院的 patients_root 和 excel")
            for field, path in paths.items():
                core.CFG[site][field] = str((old / Path(path).expanduser()).resolve())

    def existing(run):
        current, previous = (d / "outputs" / run for d in (root, old))
        if current.is_dir() and any(p.name != ".DS_Store" for p in current.iterdir()):
            return current
        return previous if previous.is_dir() else current

    # psci 的各模块直接导入路径常量，须在加载训练、评分等模块前统一选定。
    out = existing(core.CFG["run"])
    if out != core.OUT:
        core.OUT = out
        core.DATA, core.PRIVATE = out / "inputs", out / "private"
        core.NET, core.FIT = out / "networks", out / "development"
        core.BLIND, core.REPORT = out / "blind", out / "external_report"
    dest = existing("study02")
    if dest != root / "outputs/study02":
        from . import baseline
        baseline.DEST = dest


_use_existing_paths()
