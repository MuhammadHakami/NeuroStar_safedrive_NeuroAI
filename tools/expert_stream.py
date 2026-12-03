"""Stream chunks of the public SimLingo expert set (RenzKa/simlingo, the data docs/install.md names) and keep what the video head needs.

    python tools/expert_stream.py <split prefix> <chunk> [<chunk> ...]     # e.g. training_1_scenario_routes_training_random_weather_seed_1_balanced_150 1 2 3
Kept under database/simlingo/: every route's boxes and measurements (small; the labels need the others' recorded futures), and the
front image only around frames where the expert stands or creeps (speed < SLOW, 10 frames before to 8 after): the start decision.
Lidar and the augmented images are skipped; the archive is never stored. Stops (exit 1) when the disk has less than MIN_FREE_GB left.
A finished archive is marked in database/simlingo/.done/ and skipped when the command is run again (a broken stream starts its archive over).
Streaming ends as soon as every frame pinned in data/spells_stage{1,2}.json.gz is on disk (checked between routes: a route's boxes,
measurements and results come before its images in the archive, so the routes of the pinned frames are then complete).
The local copy so far held 6 scenario types of the older benchmark; B2D-C drives 27 types of the newer one (flows to enter,
turns without lights, cut-ins, blocked junctions), which the head had never seen.
"""
import gzip, json, os, re, shutil, sys, tarfile, time, urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(REPO, "database", "simlingo")
URL = "https://huggingface.co/datasets/RenzKa/simlingo/resolve/main/data_simlingo_{}_chunk_{:03d}.tar.gz"
SLOW, BEFORE, AFTER, MIN_FREE_GB = 1.0, 10, 8, 90


def keep_frames(speed: dict) -> set:
    """frame -> speed  =>  frames whose image is kept."""
    return {f + k for f, v in speed.items() if v < SLOW for k in range(-BEFORE, AFTER + 1)}


def pinned_missing() -> int:
    """How many files of the pinned training frames (front image, measurements, boxes) are not on disk yet."""
    spells = [s for n in (1, 2) for s in json.load(gzip.open(os.path.join(REPO, "data", f"spells_stage{n}.json.gz"), "rt"))]
    return sum(not os.path.exists(f"{ROOT}/data/simlingo/{s['path'].replace('measurements', k)}/{f:04}.{e}")
               for s in spells for f in s["frames"] for k, e in (("rgb", "jpg"), ("measurements", "json.gz"), ("boxes", "json.gz")))


def stream(split, chunk):
    r = urllib.request.urlopen(urllib.request.Request(URL.format(split, chunk), headers={"User-Agent": "python-urllib"}), timeout=120)
    tf = tarfile.open(fileobj=r, mode="r|gz"); route, speed, keep, n, kept, t0 = None, {}, None, 0, 0, time.time()
    for m in tf:
        parts = m.name.split("/")
        if not m.isfile() or m.name.startswith("/") or ".." in parts or len(parts) < 3: continue          # names from the network: files below ROOT only
        kind, d = parts[-2], "/".join(parts[:-2])
        if kind in ("boxes", "measurements", "rgb") and d != route:
            route, speed, keep, n = d, {}, None, n + 1
            if n % 50 == 0:
                free = shutil.disk_usage(ROOT).free / 1e9; print(f"chunk {chunk}: routes {n}, images kept {kept}, {time.time()-t0:.0f} s, free {free:.0f} GB", flush=True)
                if free < MIN_FREE_GB: print("STOP: disk", flush=True); return False
                if not pinned_missing(): print(f"chunk {chunk}: every pinned frame is on disk, stop", flush=True); return None
        if kind in ("boxes", "measurements") or parts[-1] in ("results.json.gz", "records.json.gz"):
            data = tf.extractfile(m).read()
            if kind == "measurements": speed[int(parts[-1][:4])] = float(json.loads(gzip.decompress(data))["speed"])
        elif kind == "rgb":
            keep = keep_frames(speed) if keep is None else keep          # the measurements of a route come before its images in the archive
            if int(parts[-1][:4]) not in keep: continue
            data = tf.extractfile(m).read(); kept += 1
        else: continue
        p = os.path.join(ROOT, m.name); os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f: f.write(data)
    print(f"CHUNK_DONE {chunk}: routes {n}, images kept {kept}, {time.time()-t0:.0f} s", flush=True); return True


if __name__ == "__main__":
    assert keep_frames({5: 9.0, 20: 0.2, 21: 0.0, 60: 4.0}) == set(range(10, 30))
    for c in sys.argv[2:]:
        done = os.path.join(ROOT, ".done", f"{sys.argv[1]}_chunk_{int(c):03d}")
        if os.path.exists(done): print("already done:", os.path.basename(done)); continue
        if not pinned_missing(): print("every pinned frame is on disk, skip:", os.path.basename(done)); continue
        ok = stream(sys.argv[1], int(c))
        if ok is None: break                          # stopped early: the pinned frames are complete, the archive is not
        if not ok: sys.exit(1)
        os.makedirs(os.path.dirname(done), exist_ok=True); open(done, "w").close()
