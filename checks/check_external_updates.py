"""数据端合成检查。使用临时研究目录和假预测，不加载患者或网络。"""
from contextlib import ExitStack
from io import BytesIO
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from psci import core, external_data as data, external_update as update, prepare, radiomics
from psci.core import C5, C7, code_id, digest, grid, write


def rejects(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("应拒绝无效输入")


def fake_case(folder, layer):
    i = int(folder.parent.name)
    raw = np.full((3, 4, 4, 4), i, dtype=np.float32)
    labels = np.full((4, 4, 4), layer, dtype=np.uint8)
    mask = np.stack([labels == j for j in (1, 2, 3)]).transpose(3, 0, 1, 2).astype(np.uint8)
    return None, mask, raw, labels, {}, str(i)


def case_folder(root, number):
    path = root / str(number) / "配准图像"
    path.mkdir(parents=True)
    for file in prepare.FILES:
        (path / file).write_text(str(number))
    return path


def main(root, stack):
    inputs, local, old = root / "inputs", root / "private", root / "inputs/external"
    source, dest = root / "original", root / "result"
    study = SimpleNamespace(stamp="base", folds={})
    stack.enter_context(patch.multiple(data, INPUTS=dest / "external_inputs", LOCAL=dest / "private",
                                       DATA=inputs, PRIVATE=local, OLD=old, FIT=root / "fit"))
    stack.enter_context(patch.multiple(core, DATA=inputs, PRIVATE=local))
    stack.enter_context(patch.multiple(update, SEALED=dest / "blind", DEST=dest, FIT=root / "fit"))
    stack.enter_context(patch.dict(core.P, {"bootstrap": 50, "size": 4}))
    stack.enter_context(patch.dict(core.CFG["external"], patients_root=str(source), excel=str(root / "table.xlsx")))
    stack.enter_context(patch.object(update, "locked", return_value=(None, "lock")))
    stack.enter_context(patch.object(prepare, "aligned_case", side_effect=fake_case))
    stack.enter_context(patch.object(data, "version", return_value="test"))
    home = inputs / "home"
    write(home / "manifest.json", dict(site="home", grid=grid(), ids=["H0001"], image_hashes=["home"]))
    versions = dict(code=code_id("radiomics"), mirp="test", skimage="test")
    write(home / "radiomics.json", dict(versions, manifest=digest(home / "manifest.json")))
    write(root / "fit/lock.json", {"study": {"features": digest(home / "radiomics.json")}})

    # 原始两人。工作簿含一个未配对的较小编号，另有一个无表格的目录。
    nums = [1000002, 1000003]
    evidence = {}
    for i, number in enumerate([*nums, 1000004], 1):
        folder = case_folder(source, number)
        _, _, raw, mask, _, _ = fake_case(folder, 1)
        with BytesIO() as f:
            np.savez(f, images=raw, labels=mask)
            evidence[f"E{i:04d}"] = hashlib.sha256(f.getbuffer()).hexdigest()
    ids = ["E0001", "E0002"]
    old.mkdir(parents=True)
    original = pd.DataFrame(dict(id=ids, site="external", **{k: 1 for k in C7}))
    original.to_csv(old / "cases.csv", index=False)
    key = local / "external/key.csv"
    key.parent.mkdir(parents=True)
    pd.DataFrame(dict(id=ids, number=nums)).to_csv(key, index=False)
    write(old / "manifest.json", dict(site="external", grid=grid(), ids=ids, keys=digest(key),
          cases=digest(old / "cases.csv"), image_hashes=list(map(str, nums)), raw=evidence))
    original[["id"]].assign(t1_stat_mean=2.).to_csv(old / "radiomics.csv", index=False)
    write(old / "radiomics.json", dict(versions, manifest=digest(old / "manifest.json"),
                                        features=digest(old / "radiomics.csv")))
    original_sha = digest(old / "manifest.json")
    fields = {name: [1, 1, 1] for name in prepare.FIELDS.values()}
    workbook = pd.DataFrame(fields)
    workbook["影像号"] = [1000001, *nums]
    workbook["侧脑室层"] = 1
    workbook["MOCA"] = [11, 20, 26]

    def sheet(*args, usecols, **kwargs):
        return workbook[[col for col in workbook if usecols(col)]].copy()

    def probabilities(keys):
        def generate(study, frame, cases, missing):
            return {frame.id.iloc[i]: {k: .4 for k in keys} for i in missing}
        return generate

    stack.enter_context(patch.object(pd, "read_excel", side_effect=sheet))
    extract = stack.enter_context(patch.object(radiomics, "extract_case",
                                               return_value=({"id": "external", "t1_stat_mean": 3.}, [])))
    bases = stack.enter_context(patch.object(update, "_baseline", side_effect=probabilities(update.BASE)))
    nets = stack.enter_context(patch.object(update, "_networks", side_effect=probabilities(update.NETWORKS)))
    stack.enter_context(patch.object(update, "draw_roc"))
    # 读取旧封存，确保第一次迁移也不重复预测旧病例。
    from psci import mask_external as legacy
    stack.enter_context(patch.object(legacy, "SEALED", root / "legacy"))
    write(legacy.SEALED / "current.json", dict(version="v1"))
    write(legacy.SEALED / "v1/sealed.json", {"source": {
        "development": "lock", "inputs": {"external": original_sha}}})
    saved = original[["id"]].assign(**{k: [.25, .75] for k in update.NAMES})
    stack.enter_context(patch.object(legacy, "verify", return_value=(saved, legacy.SEALED, "old")))
    assert data.refresh().id.tolist() == ids
    first, _, seal = update.predict(study)
    assert first.M8.tolist() == [.25, .75]
    extract.assert_not_called()
    bases.assert_not_called()
    nets.assert_not_called()
    assert "MOCA" not in str(data.current()[1])

    case_folder(source, 1000001)
    assert data.refresh().id.tolist() == ids + ["X0001"]
    rejects(update.verify)
    second, _, stamp = update.predict(study)
    assert stamp != seal and second.M8.tolist() == [.25, .75, .4]
    assert bases.call_args.args[-1] == nets.call_args.args[-1] == [2]
    with patch.object(update, "_outcomes") as outcomes:
        rejects(lambda: update.score(unblind=False))
        rejects(lambda: update.score(unblind=True, expected=seal))
        outcomes.assert_not_called()
    _, _, report = update.score(unblind=True, expected=stamp)
    assert pd.read_csv(report / "metrics.csv").n.eq(3).all()
    assert pd.read_csv(report / "subgroups.csv").query("group == 'added'").auc.isna().all()
    workbook.sort_values("影像号", ascending=False, inplace=True)
    data.refresh()
    assert update.predict(study)[2] == stamp
    assert update.score(unblind=True, expected=stamp)[2] == report
    assert extract.call_count == bases.call_count == nets.call_count == 1
    workbook.loc[workbook["影像号"] == 1000001, "年龄"] = 70
    data.refresh()
    update.predict(study)
    assert bases.call_count == 2 and nets.call_count == extract.call_count == 1
    assert digest(old / "manifest.json") == original_sha
    workbook["影像号"] = 1000001
    rejects(data.refresh)
    rejects(update.verify)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        main(Path(tmp), stack)
    print("外院增补合成检查通过")
