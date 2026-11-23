import importlib.util
from pathlib import Path

def load_launcher():
    p=Path(__file__).resolve().parents[1] / "scripts/run_training.py"
    spec=importlib.util.spec_from_file_location("inform_training_launcher",p)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def test_training_dry_run(tmp_path):
    launcher=load_launcher()
    args=["--model","full"]
    for name in launcher.CORPORA:
        folder=tmp_path/name
        folder.mkdir()
        args += ["--corpus", f"{name}={folder}"]
    normal=tmp_path/"normalization.json"
    normal.write_text('{"normalization": {"center": 0, "scale": 1}}')
    args += ["--normalization-json",str(normal),"--output-root",str(tmp_path/"out"),"--dry-run"]
    cmd,dry=launcher.build_command(args)
    assert dry
    assert cmd[1].endswith("training/train_inform.py")
    assert len([x for x in cmd if x=="--corpus"])==8
    assert "--architecture-from" not in cmd
