"""plans.use_nn_inference reaches configs["plan_train"] through the real det loader (blank or absent: True) and
leaves the preprocessing folder codes alone. Reads the lidc project and the LIDC-HATS checkpoint on this host."""
import re
import shutil
import zipfile
from pathlib import Path

import fran
import openpyxl
import pytest
from fran.configs.parser import ConfigMaker
from fran.inference.base import load_params
from fran.managers import Project
from fran.trainers import pinned_checkpoint
from fran.utils.folder_names import FolderNames

from det3d.configs.parser import ConfigMakerDet

WORKBOOKS = Path(fran.__file__).parents[1] / "configurations"
DET_WORKBOOK = "experiment_configs_det.xlsx"
PLANS_SHEET = "xl/worksheets/sheet8.xml"
LIDC_HATS_LBD = Path("/r/datasets/preprocessed/lidc/lbd/159fbe26")


def _lungs_plan1_cell():
    """Cell of plans.use_nn_inference in the row mnemonic=lungs, id=1."""
    sheet = openpyxl.load_workbook(WORKBOOKS / DET_WORKBOOK, read_only=True)["plans"]
    rows = list(sheet.iter_rows(values_only=True))
    column = rows[0].index("use_nn_inference")
    row = next(i for i, values in enumerate(rows) if values[0] == "lungs" and values[1] == 1)
    cell = f"{openpyxl.utils.get_column_letter(column + 1)}{row + 1}"
    return cell


def _workbook_folder(tmp_path, cell_xml):
    """Copy both workbooks into tmp_path with the lungs/1 use_nn_inference cell replaced by `cell_xml`."""
    shutil.copy(WORKBOOKS / ConfigMaker.CONFIG_FILENAME, tmp_path)
    cell = _lungs_plan1_cell()
    with zipfile.ZipFile(WORKBOOKS / DET_WORKBOOK) as zin, zipfile.ZipFile(tmp_path / DET_WORKBOOK, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == PLANS_SHEET:
                sheet = data.decode()
                sheet, n = re.subn(rf'<c r="{cell}"[^>]*>.*?</c>', cell_xml.format(cell=cell), sheet, count=1)
                assert n == 1
                data = sheet.encode()
            zout.writestr(info, data, compress_type=info.compress_type)
    return tmp_path


def _lidc_plan(monkeypatch, folder):
    monkeypatch.setattr(ConfigMaker, "configurations_folder", staticmethod(lambda: folder))
    project = Project("lidc")
    maker = ConfigMakerDet(project)
    maker.setup(1)
    return project, maker


def test_workbook_rows_are_true(monkeypatch):
    project, maker = _lidc_plan(monkeypatch, WORKBOOKS)
    plan = maker.configs["plan_train"]
    assert plan["use_nn_inference"] is True
    without_switch = plan.copy()
    del without_switch["use_nn_inference"]
    expected = FolderNames(project, without_switch)
    actual = FolderNames(project, plan)
    assert actual.lbd_folder == expected.lbd_folder
    assert actual.lbd_code == "9e3e6df2"


@pytest.mark.parametrize("cell_xml, expected", [
    ('<c r="{cell}" s="1" t="b"><v>0</v></c>', False),
    ("", True),
])
def test_false_and_blank_cells(monkeypatch, tmp_path, cell_xml, expected):
    _, maker = _lidc_plan(monkeypatch, _workbook_folder(tmp_path, cell_xml))
    assert maker.configs["plan_train"]["use_nn_inference"] is expected


def test_named_plan_definition_excludes_field(monkeypatch):
    """An inference setting must not enter a named plan's structural definition."""
    _, maker = _lidc_plan(monkeypatch, WORKBOOKS)
    maker._named_plan = ("nn-switch-probe", 1, [1.0, 1.0, 1.0])
    plan = maker.read_plan("nn-switch-probe")
    assert plan["use_nn_inference"] is True
    assert "use_nn_inference" not in plan["_plan_definition"]["plan"]


def test_lidc_hats_lbd_folder_unchanged():
    plan = load_params(pinned_checkpoint("LIDC-HATS"))["configs"]["plan_train"]
    assert "use_nn_inference" not in plan
    assert FolderNames(Project("lidc"), plan).lbd_folder == LIDC_HATS_LBD
