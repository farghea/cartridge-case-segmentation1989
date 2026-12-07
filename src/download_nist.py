"""Download the NIST photos that have a Dundee mask.

Walks the public NIST Ballistics Toolmark Research Database (NRBTD) pages, study -> firearm ->
cartridge, and downloads each 2D reflectance photo whose name appears in the Dundee mask list as
soon as it is found. It is polite (one request at a time, 1 s pause, back-off on errors) and
resumable (photos already on disk are skipped), so it can be stopped at any time.

Every measurement file seen is appended to an index CSV, and progress is logged line by line.

Usage:
    python src/download_nist.py data/dundee_image_names.txt data/nist/images data/nist/nist_index.csv

data/dundee_image_names.txt has one Dundee image name per line (the part after "_ImageName-" in
the mask file names; see README).
"""
import csv
import html
import os
import re
import subprocess
import sys
import time

BASE = "https://tsapps.nist.gov"
STUDIES = {  # NRBTD study id -> study name
    "abffbbda-497e-45d2-9b61-f82140ec620a": "Cary Persistence",
    "88b25e85-7b5c-4f2b-921c-05bf47b4b5f9": "DeKinder-Tulleners",
    "e7a8aab8-8d5a-44ac-b2be-f0de7c2ca505": "Fadul (2011)",
    "4908a64a-702c-4203-a945-6279df3acf3f": "Hamby Hi-Point C9 Slides",
    "f978e3ab-09bd-439d-82c0-ad72c6593d1d": "NBIDE",
    "d3434466-d7e9-4140-81ef-48162d94d2c6": "PopStat Colt",
    "8757505a-9075-4e6b-9a9f-acddf6cec951": "PopStat Glock",
    "3778c0e7-4fd3-40d0-8e15-bc85aed07237": "PopStat Ruger",
    "46169efb-47f8-46b9-82ec-8d2551ba9863": "PopStat S&W",
    "ae1f263b-8df8-4808-95dc-6459d3616ccc": "PopStat Sig Sauer",
    "f52f4ab2-43f4-4ad2-8ea1-d42a8d1d80aa": "Weller (2012) P95",
}


def norm(name):
    """Dundee writes 'Fadul-1-1-BF-R' for the NIST file 'Fadul 1-1 BF R.png'."""
    return re.sub(r"[\s_\-]+", "-", os.path.splitext(name.strip())[0].lower())


def clean(cell):
    """Text of an HTML table cell."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", cell))).strip()


def ids(page, kind):
    """Ids of the linked detail pages of one kind (Firearm, Cartridge, ...)."""
    return sorted(set(re.findall(rf"/NRBTD/Studies/{kind}/Details/([0-9a-f-]+)", page)))


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def curl(url, out=None, tries=4):
    """GET a page (returns its text) or download to `out` (returns True). Empty/False on failure."""
    for i in range(tries):
        time.sleep(1 + 5 * i)  # polite pacing, longer back-off on retries
        cmd = ["curl", "-sfL", "--max-time", "180", url] + (["-o", out] if out else [])
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode == 0:
            return True if out else r.stdout.decode("utf-8", "replace")
    log(f"FAIL {url}")
    return False if out else ""


def measurements(cartridge_page):
    """(measurement id, file name, type, measurand) for each row of a cartridge's table."""
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", cartridge_page, re.S):
        m = re.search(r"CartridgeMeasurement/Details/([0-9a-f-]+)", row)
        if not m:
            continue
        c = [clean(x) for x in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
        yield m.group(1), c[0], (c[4] if len(c) > 4 else ""), (c[5] if len(c) > 5 else "")


def main():
    names_file, out_dir, index_csv = sys.argv[1:4]
    with open(names_file) as f:
        want = {norm(line) for line in f if line.strip()}
    have = set()
    if os.path.isdir(out_dir):
        have = {norm(f) for _, _, fs in os.walk(out_dir) for f in fs if f.lower().endswith(".png")}
    got = len(have & want)
    log(f"target {len(want)} Dundee images, already on disk {got}")

    new_index = not os.path.exists(index_csv)
    with open(index_csv, "a", newline="") as idx:
        w = csv.writer(idx)
        if new_index:
            w.writerow(["study", "firearm_id", "case_id", "meas_id", "file_name", "meas_type", "measurand"])
        for sid, study in STUDIES.items():
            firearms = ids(curl(f"{BASE}/NRBTD/Studies/Studies/Details/{sid}"), "Firearm")
            log(f"== {study}: {len(firearms)} firearms")
            for fa in firearms:
                for cid in ids(curl(f"{BASE}/NRBTD/Studies/Firearm/Details/{fa}"), "Cartridge"):
                    page = curl(f"{BASE}/NRBTD/Studies/Cartridge/Details/{cid}")
                    for mid, fname, mtype, measurand in measurements(page):
                        w.writerow([study, fa, cid, mid, fname, mtype, measurand])
                        idx.flush()
                        k = norm(fname)
                        if k not in want or k in have:
                            continue
                        d = os.path.join(out_dir, study)
                        os.makedirs(d, exist_ok=True)
                        path = os.path.join(d, fname)
                        url = f"{BASE}/NRBTD/Studies/CartridgeMeasurement/DownloadMeasurement/{mid}"
                        if curl(url, path + ".part"):
                            os.replace(path + ".part", path)
                            have.add(k)
                            got += 1
                            log(f"[{got}/{len(want)}] {study} / {fname}")
    log(f"DONE: {got}/{len(want)} Dundee images downloaded")


if __name__ == "__main__":
    main()
