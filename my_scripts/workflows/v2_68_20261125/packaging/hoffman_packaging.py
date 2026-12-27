"""Build the three singlet64 releases using the fully audited 1127477 return."""
import argparse
import gzip
import hashlib
import importlib.util
import json
import ctypes
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import statistics
import tarfile
import tempfile

OLD_ID="hoffman_singlet32_continuation_20261108_r4"
OLD_PIN="c31f6331b107fd3e3c3646e723307227299e1ce55c524a3a274a620bdc4bd744"
AUDIT_SHA="ca7a33e0c4b44ef36746eb82a952f183b23b95c1acac6f35cd2f33333ed47dd5"
ARCHIVE_SHA="9dc2022a5a774d1f2ae4bd8e5ac26eb38921ea6a31c27cfc10b021139543bdc6"
REMOTE="/u/scratch/c/cluster_user/py-s-d-tdgl/results/"
ROWS={"sd":"sd_c2_plus","sid":"sid_plus","did":"dd_n170_q160_standard__dd_complex_field_plus"}
SINGLET=set(ROWS)
ROWS.update(pstd="triplet_g150_standard__perturbed_field_plus",pc2="triplet_g150_c2__pp_complex_field_plus",
            pc2bar="triplet_g150_c2__pp_conjugate_field_plus",sstd="s_standard_plus",sc2="s_c2_plus")
RUN="hoffman_positive64_20261111"
MOD="my_scripts.simulations.singlet64"
SPECS=(8,8,16,"1-00:00:00",8,85500)

def require(value,message):
    if not value:
        raise ValueError(message)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def record(path):
    return dict(bytes=path.stat().st_size,sha256=digest(path))

def read(path):
    return json.loads(path.read_bytes())

def put(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("xb") as stream:
        stream.write(data)

def write(path,data):
    put(path,(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())

def name(alias):
    return "hoffman_"+alias+"64_20261111_r1"

def module(path):
    spec=importlib.util.spec_from_file_location("stage_"+path.stem,path)
    item=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(item)
    return item

def tar_gz(root,destination,files):
    with destination.open("xb") as raw:
        with gzip.GzipFile(filename="",mode="wb",fileobj=raw,compresslevel=4,mtime=0) as gz:
            with tarfile.open(fileobj=gz,mode="w|") as tar:
                for n in sorted(files):
                    p=root/n
                    entry=tarfile.TarInfo(root.name+"/"+n)
                    entry.size=p.stat().st_size
                    entry.mode=0o755 if n=="worker.sh" else 0o644
                    with p.open("rb") as stream:
                        tar.addfile(entry,stream)

def pinned_return(folder,archive_sha,release_id):
    # A repeat prepare-return can replace return_target.json with a newer snapshot.
    # Use the durable receipt for this exact audited archive, independent of the pointer.
    for path in sorted((folder/"returned").glob("compact-*.receipt.json")):
        target=read(path)
        rc=target["receipt"]
        if rc["sha256"]==archive_sha and rc["release_id"]==release_id:
            require(path.name==rc["snapshot"]+".receipt.json","Receipt snapshot name differs")
            archive=folder/"returned"/(rc["snapshot"]+".tar.gz")
            require(archive.is_file() and not archive.is_symlink() and digest(archive)==archive_sha,"Archived snapshot changed")
            return target,archive
    raise ValueError("Missing archived receipt for "+release_id+" "+archive_sha)

def inputs(repo,group):
    aliases=[key for key in ROWS if (key in SINGLET)==(group=="singlet")]
    row_ids={ROWS[key] for key in aliases}
    if group=="singlet":
        folder=repo/"output/hoffman_continuations_20261108_r4/singlet"
        old_id,old_pin,archive_sha=OLD_ID,OLD_PIN,ARCHIVE_SHA
        job_id,file_count="1127477",6424
        snap_id="c18455689fb105d6c8638dfd9cec10d069c104d863d62a8c90da9bb2452c1431"
        sealed=repo/"output/hoffman_continuation_return_audit_20261110_r1/singlet.json"
        require(digest(sealed)==AUDIT_SHA,"Changed singlet audit")
    else:
        folder=repo/"output/hoffman_finish_20261110_r1/refined32"
        old_id="hoffman_refined32_finish_20261110_r1"
        old_pin="d360d01b19d8af16ba31758ea3e947da000ef68fb92b5b6343d54ad70c2a5447"
        archive_sha="0b2cb81fc5bf5bdfce3daa5ce4b1d96fdf24c3ccfa686ab93b549c4e8acbc528"
        job_id,file_count="1417922",10374
        snap_id="74d49f596d5e493e051530dbc39976ab3d1afe82857b0527b1d8f7e668c975a3"
    root=folder/old_id
    require(digest(root/"frozen.json")==old_pin,"Wrong frozen predecessor")
    inventory=read(root/"frozen.json")["files"]
    require(all(not (root/n).is_symlink() and record(root/n)==v for n,v in inventory.items()),"Predecessor frozen payload changed")
    target,archive=pinned_return(folder,archive_sha,old_id)
    receipt=target["receipt"]
    sidecar=archive.with_name(receipt["snapshot"]+".receipt.json")
    require(target==read(sidecar) and receipt["sha256"]==archive_sha and receipt["pin"]==old_pin
            and archive.stat().st_size==receipt["bytes"] and digest(archive)==archive_sha,"Return binding differs")
    launcher=module(root/"launch.py")
    proto=launcher.verify(root,old_pin)
    verified=launcher.verify_return(archive,target,old_pin,proto,launcher.helpers(root,old_pin))
    require(verified==read(archive.with_name(receipt["snapshot"]+".validation.json"))
            and verified["files"]==file_count,"Return validation differs")
    files={"frozen.json":old_pin,"returns/"+receipt["snapshot"]+".json":target["receipt_sha256"]}
    snap="results/observations/reductions/"+snap_id+"/"
    refs={snap+r+"__"+g+".npz":(r,g) for r in row_ids for g in ("grid32","shift32")}
    maps={}
    donors={r:{} for r in row_ids}
    times={r:[] for r in row_ids}
    for_rows={r["row_id"]:r for r in read(root/"packet/manifest.json")["rows"]}
    with tarfile.open(archive,"r|gz") as t:
        for member in t:
            n=member.name
            if n in launcher.RECEIPTS:
                raw=t.extractfile(member).read()
                files[n]=sha(raw)
                if n in ("submission.json","release.json"):
                    require(json.loads(raw)["job_id"]==job_id,"Unexpected predecessor assignment")
            elif n=="results/reduction_terminal.json":
                terminal=json.load(t.extractfile(member))
                require(terminal["job_id"]==job_id and terminal["returncode"]==0 and not terminal["timed_out"],"Reduction incomplete")
            elif n in refs:
                maps[refs[n]]=t.extractfile(member).read()
            elif n==snap+"report.json":
                reduction=json.load(t.extractfile(member))
            elif n==snap+"checksums.json":
                ref_sums=json.load(t.extractfile(member))
            elif n.startswith("results/observations/samples/") and n.endswith(".json"):
                raw=t.extractfile(member).read()
                m=json.loads(raw); rid=m["row_id"]; idx=m["task_index"]
                require(n==f"results/observations/samples/{rid}/twist_{idx:04d}.json"
                        and m["endpoint_id"]==for_rows[rid]["id"]
                        and str(idx) not in donors[rid],"Wrong historical sample")
                donors[rid][str(idx)]=dict(metadata_sha256=sha(raw),raw_sha256=m["file_sha256"])
                times[rid].append(m["measurement"]["sample_wall_seconds"])
    require(all(set(donors[r])==set(map(str,range(2048))) for r in row_ids) and len(maps)==2*len(row_ids),"Sample counts differ")
    require(reduction["snapshot"]==snap_id and reduction["all_rows_complete"]
            and reduction["raw_metadata_sha256"]=={r+":"+i:v["metadata_sha256"] for r in donors for i,v in donors[r].items()}
            and all(sha(raw)==ref_sums[r+"__"+g+".npz"] for (r,g),raw in maps.items()),"Reduction binding differs")
    require(all(set(x["grid_coverage"])=={"grid8","shift8","grid16","shift16","grid32","shift32"}
                and x["full_twist_coverage"] and all(g["completed_samples"]==g["expected_samples"] and g["total_weight"]==1
                   for g in x["grid_coverage"].values()) for x in reduction["rows"]), "Incomplete grid coverage")
    require(set(r["row_id"] for r in reduction["rows"])==row_ids
            and (root/"frozen.json").is_file() and "submission.json" in files and "release.json" in files
            and terminal["execution_finished"] is True,"Missing terminal binding")
    return root,inventory,proto,job_id,reduction,files,maps,donors,times

def clone(src,dst):
    if hasattr(os,"uname") and os.uname().sysname=="Darwin":
        if ctypes.CDLL(None).clonefile(os.fsencode(src),os.fsencode(dst),0)==0:
            return
    shutil.copyfile(src,dst)

def make(stage,alias,data,kit):
    old,inventory,proto,job_id,reduction,remote_files,maps,donors,times=data
    rid=ROWS[alias]
    release=name(alias)
    root=stage/alias/release
    root.mkdir(parents=True)
    for n in inventory:
        if n.startswith(("source/","packet/")):
            src,dst=old/n,root/n
            dst.parent.mkdir(parents=True,exist_ok=True)
            clone(src,dst)
    # New source identity covers the worker and acquisition plan, preserving every
    # original numerical module and method byte that contributes to the raw binding.
    worker=(kit/"singlet64.py").read_text()
    if alias not in SINGLET:
        worker=worker.replace("import hoffman_singlet32_20261105 as old","import hoffman_vortex_refined32 as old")
    (root/"source/my_scripts/simulations/singlet64.py").write_text(worker)
    for n in ("control_utils.py","transport.py","retired_guard.py","queue_guard.py","held_guard.py","worker.sh"):
        shutil.copyfile(old/n,root/n)
    (root/"worker.sh").chmod(0o755)
    shutil.copyfile(kit/"launch.py",root/"launch.py")
    earlier={r["row_id"]:r for r in reduction["rows"]}[rid]
    source_row=next(r for r in read(root/"packet/manifest.json")["rows"] if r["row_id"]==rid)
    refs={}
    for g in ("grid32","shift32"):
        raw=maps[(rid,g)]
        put(root/"reference"/(g+".npz"),raw)
        refs[g]=sha(raw)
    gates={k:earlier[k] for k in ("prior_nested_pass_credit","consecutive_nested_passes","required_consecutive_nested_passes",
            "channel_sampling_passed","spectral_acceptance","full_twist_coverage","comparisons")}
    require(earlier["endpoint_id"]==source_row["id"] and earlier["spectral_acceptance"] is False,
            "Saved campaign gates differ")
    plan=dict(predecessor_job_id=job_id,predecessor_root=REMOTE+old.name,previous_binding=reduction["binding"],
              old_reduction_snapshot=reduction["snapshot"],row_id=rid,endpoint_id=source_row["id"],
              checkpoint_sha256=source_row["checkpoint_sha256"],gap_fingerprint=source_row["evaluated_gap_fingerprint"],
              donors=donors[rid],reference=refs,reference_bounds=earlier["reduction_roundoff_bounds"],
              prior_gates=gates,observation_grid=64,coordinate_denominator=128,prior_weight_per_sample=1/1024,
              new_weight_per_sample=1/4096,new_twists=6144,reused_twists=2048,allocation_lanes=16 if alias=="sc2" else 8,
              predecessor_mean_seconds=statistics.mean(times[rid]),predecessor_p95_seconds=statistics.quantiles(times[rid],n=20)[-1],
              physical_acceptance=False,spectral_acceptance=False)
    write(root/"extension.json",plan)
    count,cpus,mem,wall,live,budget=SPECS
    if alias=="sc2": count=live=16
    settings=dict(proto,release_id=release,job_name=f"h2_{alias}64_1111",login_stage="frozen_bytes",
                  resources=dict(task_count=count,cpus=cpus,memory_gib=mem,walltime=wall,concurrency=live,
                                 reserved_cpus=count*cpus,budget_seconds=budget),
                  minimum_scratch_bytes=60*1024**3,reduction_budget_seconds=7200,
                  continuation_predecessor=dict(root=REMOTE+old.name,job_id=job_id,files=remote_files))
    for k,action in (("worker","run"),("preflight","preflight"),("lanes_check","complete"),("reducer","reduce")):
        args=[action,"{root}","--pin","{pin}"]
        if k=="worker": args+=["--task","{task}","--budget","{budget}"]
        settings[k]=dict(module=MOD,args=args)
    write(root/"protocol.json",settings)
    files={p.relative_to(root).as_posix():record(p) for p in sorted(root.rglob("*")) if p.is_file()}
    write(root/"frozen.json",dict(schema=settings["schema"]+".frozen",release_id=release,files=files,
                                 immutable_directories=sorted(p.name for p in root.iterdir() if p.is_dir())))
    pin=digest(root/"frozen.json")
    module(root/"launch.py").verify(root,pin)
    archive=root.with_name(release+".tar.gz")
    tar_gz(root,archive,[*files,"frozen.json"])
    result=dict(release_id=release,pin=pin,archive_sha256=digest(archive),archive_bytes=archive.stat().st_size,
                files=len(files)+1,reserved_cpus=count*cpus,previous_job_id=job_id,row_id=rid,
                new_observations=6144,verified_on_allocation_for_reuse=2048,uploaded=False,submitted=False,released=False)
    write(root.parent/"release.json",result)
    wrapper=(kit/"stage.template").read_text().replace("__RELEASE__",release).replace("__PIN__",pin).replace("__LAUNCH__",files["launch.py"]["sha256"])
    put(root.parent/"user_stage.sh",wrapper.encode())
    (root.parent/"user_stage.sh").chmod(0o755)
    return result

def scientific_receipts_match(actual,expected):
    if set(actual)!=set(expected): return False
    ignore={"archive_sha256","archive_bytes"}
    return all({k:v for k,v in actual[a].items() if k not in ignore}==
               {k:v for k,v in expected[a].items() if k not in ignore} for a in expected)

def verify_tar(path,release,inventory):
    seen=set()
    with tarfile.open(path,"r|gz") as t:
        for m in t:
            p=PurePosixPath(m.name)
            require(m.isfile() and p.parts[0]==release and len(p.parts)>1 and str(p)==m.name and ".." not in p.parts,"Unexpected archive member")
            n=str(p.relative_to(release))
            require(n not in seen and n in inventory and m.size==inventory[n]["bytes"],"Upload inventory differs")
            stream=t.extractfile(m)
            h=hashlib.sha256()
            for block in iter(lambda:stream.read(1048576),b""): h.update(block)
            require(h.hexdigest()==inventory[n]["sha256"],"Upload payload differs")
            seen.add(n)
    require(seen==set(inventory),"Missing upload payload")

def verify_installed(dest,expected,kit):
    actual=read(dest/"releases.json")
    require(not dest.is_symlink() and scientific_receipts_match(actual,expected),"Existing target differs")
    for alias, receipt in actual.items():
        root=dest/alias/name(alias)
        require(digest(root/"frozen.json")==receipt["pin"] and read(root.parent/"release.json")==receipt
                and digest(root.with_name(root.name+".tar.gz"))==receipt["archive_sha256"],"Existing receipt or archive differs")
        inventory=read(root/"frozen.json")["files"]
        require(all(record(root/n)==v for n,v in inventory.items()),"Installed frozen contents differ")
        if receipt["archive_sha256"]!=expected[alias]["archive_sha256"]:
            verify_tar(root.with_name(root.name+".tar.gz"),root.name,dict(inventory,**{"frozen.json":record(root/"frozen.json")}))
        wrapper=(kit/"stage.template").read_text().replace("__RELEASE__",root.name).replace("__PIN__",receipt["pin"]).replace("__LAUNCH__",inventory["launch.py"]["sha256"])
        require((root.parent/"user_stage.sh").read_text()==wrapper,"Installed wrapper differs")
    require((dest/"jobs.sh").read_bytes()==(kit/"jobs.sh").read_bytes(),"Dispatcher changed")

def build(repo,dest,kit,expected=None):
    if dest.exists():
        require(expected is not None,"Destination already in use")
        verify_installed(dest,expected,kit)
        return
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix=".prepare-singlet64-") as tmp:
        stage=Path(tmp).resolve()/"run"
        results={}
        for group in ("refined","singlet"):
            data=inputs(repo,group)
            for a in ROWS:
                if (a in SINGLET)==(group=="singlet"):
                    results[a]=make(stage,a,data,kit)
            del data
        if expected is not None:
            require(scientific_receipts_match(results,expected),"Frozen payload differs from validated build")
            for alias,r in results.items():
                folder=stage/alias/r["release_id"]
                inventory=read(folder/"frozen.json")["files"]
                verify_tar(folder.with_name(folder.name+".tar.gz"),folder.name,dict(inventory,**{"frozen.json":record(folder/"frozen.json")}))
        write(stage/"releases.json",results)
        for n in ("jobs.sh","USER_COMMANDS.md","REPORT.md"):
            shutil.copyfile(kit/n,stage/n)
        (stage/"jobs.sh").chmod(0o755)
        support=stage/"build"
        support.mkdir()
        for n in ("build.py","launch.py","singlet64.py","stage.template","jobs.sh","USER_COMMANDS.md","REPORT.md","test_workflow.py"):
            shutil.copyfile(kit/n,support/n)
        stage.rename(dest)
    print(dest)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--repo",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    a=cli.parse_args()
    build(a.repo.resolve(),a.output.absolute(),Path(__file__).resolve().parent)
