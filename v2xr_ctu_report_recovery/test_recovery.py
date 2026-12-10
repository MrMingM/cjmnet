"""Exercise the archived report and the recovery on synthetic, sealed CPU results."""
import csv
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
BASE = "v2xr_conditional_task_utility"
RECOVERY = "v2xr_ctu_report_recovery"

FIXTURE = """
import gzip
import json
import os
from pathlib import Path
from v2xr_conditional_task_utility.common import GROUPS, HERE, REPO, WEATHER, bound, read, seal, source_id, write

root = Path(os.environ["CTU_OUT"])
cfg = read(HERE/"config.json") | {"validation_frames":2}
keys = [["scene_a","000000"],["scene_b","000004"]]
corners = [[1,1,0],[1,-1,0],[-1,-1,0],[-1,1,0],
           [1,1,1],[1,-1,1],[-1,-1,1],[-1,1,1]]
gt = [[{"object_id":"target", "corners":corners}] for _ in keys]
info = dict(config=cfg, validation_keys=keys, pilot=[1], fixed_gt=gt, asset_hashes={},
            source=source_id(), paths={"runtime":str(REPO/"v2xr_official_repro/upstream")})
folder = root/"preflight"
contract = bound(folder,info,False)
write(folder/"RUN_CONTRACT.json",info)
seal(folder,contract,["RUN_CONTRACT.json"])

metric = dict(gt=1,tp=[1],fp=[0],score=[.9],pairs=[dict(object_id="target",prediction_index=0)])
fixed = dict.fromkeys(("0.3","0.5","0.7"),metric)
arm = dict(fixed=fixed,boxes=[corners],scores=[.9])
for job in GROUPS:
    for weather in WEATHER:
        scopes = ("full20","fixed20") if job=="D3" else ("full20",)
        for scope in scopes:
            stage = root/"evaluation"/job/"20"/scope/weather
            indices = [1] if scope=="fixed20" else [0,1]
            cid = bound(stage,dict(indices=indices,scope=scope,weather=weather),False)
            paths = ["METRICS.json"]
            write(stage/paths[0],{"scores":[]})
            (stage/"frames").mkdir()
            for idx in indices:
                arms = dict.fromkeys(("00","10","01","11"),arm) if scope=="fixed20" else {"full":arm}
                data = dict(frame=keys[idx],arms=arms)
                if scope=="full20":
                    data["targets"]=[dict(id="target",lidar=[1,0],radar=[0,1],distance=5)]
                    if job=="D3":
                        data["target_choices"]={"target":{"cls":1,"reg":2}}
                path = f"frames/{idx:04d}.json.gz"
                with gzip.open(stage/path,"wt",encoding="utf8") as stream:
                    json.dump(dict(key={"contract":cid,"input":f"hash_{idx}"},payload=data),stream)
                paths.append(path)
            seal(stage,cid,paths)

    for stage_name in ("train","smoke"):
        stage = root/stage_name/job
        cid = bound(stage,{"job":job},False)
        init = dict(native="native",rng_before="before",rng_after="after",gspr="gspr",extras={})
        summary = dict(initial=init,logical_stage=1,input_sha="input",native="native",gspr="gspr",smoke={})
        names = ["TRAINING_HISTORY.json","MEMORY_RUNTIME_REPORT.json"]
        names += ["BYPASS_GRADIENT_REPORT.json"] if stage_name=="train" else [
            "LOSS_EQUIVALENCE_REPORT.json","GRADIENT_PATH_REPORT.json","SMOKE_TEST_REPORT.json"]
        for path in names:
            write(stage/path,[summary] if path==names[0] else {})
        seal(stage,cid,names)
write(root/"RUN_STATUS.json",{"tasks":{"eval-D2":{"status":"complete","exit":0},
                                      "report-shared":{"status":"failed","exit":1}}})
"""


def hash_tree(root):
    return {p.relative_to(root):sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


def run():
    with TemporaryDirectory(prefix="ctur_") as tmp:
        folder=Path(tmp)
        source,output=folder/"source",folder/"output"
        for name,dest in ((BASE,source),(RECOVERY,folder)):
            with ZipFile(ROOT/"HG"/f"{name}.zip") as archive:
                archive.extractall(dest)
        env=os.environ.copy()
        env.update(CTU_OUT=str(output),PYTHONHASHSEED="20261017",PYTHONPATH=str(source))

        def command(code):
            return subprocess.run([sys.executable,"-B","-c",code],cwd=source,env=env,
                                  capture_output=True,text=True,encoding="utf8",errors="replace")

        result=command(FIXTURE)
        assert result.returncode==0,result.stderr
        originals={key:hash_tree(output/key) for key in ("train","evaluation","smoke","preflight")}
        base=hash_tree(source)
        old=command("""
from v2xr_conditional_task_utility.common import boot, locations, setup
root=locations()["output"]
info=setup(root)
boot(info["paths"]["runtime"])
from v2xr_conditional_task_utility.analyze import report
report(root,info)
""")
        assert old.returncode!=0 and "KeyError: 'index'" in old.stderr,old.stderr
        fixed=command(f"""
from contextlib import nullcontext
from pathlib import Path
import sys
sys.path.insert(0,{str(folder/RECOVERY)!r})
from v2xr_conditional_task_utility import common
if sys.platform == "win32":
    common.lock=lambda path:nullcontext()
from recover import main
sys.exit(main(Path({str(source.resolve())!r})))
""")
        assert fixed.returncode==0,fixed.stdout+"\n"+fixed.stderr
        assert "COMPLETE report-shared CPU recovery exit=0" in fixed.stdout,fixed.stdout
        import json
        for name in ("RESULTS.md","REPORT_INDEX.json","REPORT_RECOVERY.json","TARGET_STRATIFIED_COMPARISON.csv"):
            assert (output/name).is_file(),name
        decision=json.loads((output/"RESEARCH_DECISION.json").read_text(encoding="utf8"))
        assert decision["complete"] and decision["matched_training"],decision
        status=json.loads((output/"RUN_STATUS.json").read_text(encoding="utf8"))["tasks"]
        assert status["eval-D2"]=={"status":"complete","exit":0}
        assert status["report-shared"]["exit"]==0 and status["report-shared"]["recovery"]
        with (output/"FROZEN_INTERVENTION_REPORT.csv").open(encoding="utf8") as stream:
            kept=[r for r in csv.DictReader(stream) if r["scope"]=="fixed20"]
        assert len(kept)==12 and all(int(r["frames"])==1 for r in kept),kept
        assert base==hash_tree(source)
        assert all(originals[key]==hash_tree(output/key) for key in originals)
        print("PASS reproduced original failure and generated all 12 fixed-arm/weather comparisons from sealed CPU fixtures")


if __name__=="__main__":
    run()
