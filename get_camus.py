"""Fast parallel download of CAMUS ED/ES images+labels+info and the official split (~0.5 GB).
Usage: python get_camus.py [out_dir]   (default ./camus)"""
import os, re, sys, requests
from concurrent.futures import ThreadPoolExecutor
API = "https://humanheart-project.creatis.insa-lyon.fr/database/api/v1"
OUT = sys.argv[1] if len(sys.argv) > 1 else "camus"
get = lambda path, **p: requests.get(f"{API}/{path}", params=p, timeout=60).json()
pf = get("folder", parentType="folder", parentId="63fde55f73e9f004868fb7ac", limit=0)
keep = re.compile(r"_(2CH|4CH)_(ED|ES)(_gt)?\.nii\.gz$|^Info_(2|4)CH\.cfg$")
with ThreadPoolExecutor(32) as ex:
    jobs = [j for l in ex.map(lambda f: [(f["name"], it) for it in get("item", folderId=f["_id"], limit=0)
                                         if keep.search(it["name"])], pf) for j in l]
print(len(pf), "patients,", len(jobs), "files")
def dl(job):
    d = os.path.join(OUT, "database_nifti", job[0]); os.makedirs(d, exist_ok=True)
    p = os.path.join(d, job[1]["name"])
    if not os.path.exists(p):
        r = requests.get(f"{API}/item/{job[1]['_id']}/download", timeout=120); r.raise_for_status()
        open(p + ".part", "wb").write(r.content); os.replace(p + ".part", p)
done = 0
with ThreadPoolExecutor(32) as ex:
    for _ in ex.map(dl, jobs):
        done += 1
        if done % 500 == 0: print(f"{done}/{len(jobs)}", flush=True)
d = os.path.join(OUT, "database_split"); os.makedirs(d, exist_ok=True)
for it in get("item", folderId="66e27d12961576b1bad4e4e1", limit=0):
    open(os.path.join(d, it["name"]), "wb").write(requests.get(f"{API}/item/{it['_id']}/download").content)
print("done:", OUT)
