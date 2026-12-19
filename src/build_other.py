"""Build the 'Other' (not a potato leaf) class from Open Images V7 validation + test.

Steps (run from the project root):
  python -m src.build_other select      # choose candidates from the metadata CSVs
  python -m src.build_other download    # fetch them into data/other_raw/_candidates/
  python -m src.build_other sheets      # dedupe + numbered contact sheets for a visual check
  python -m src.build_other finalize    # 3,000 images -> other_raw/Other, resized_trim/Other, splits.csv

Licence: images are listed as CC BY 2.0 (checked per image), annotations CC BY 4.0 (Google).
Metadata CSVs must already be in data/other_raw/_meta/.
"""
import collections
import csv
import hashlib
import json
import random
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageDraw, ImageOps

from src.data import ROOT, SEED, SPLITS_CSV

RAW = ROOT / "data" / "other_raw"
META = RAW / "_meta"
CAND = RAW / "_candidates"
FINAL = RAW / "Other"
CC_BY_2 = "https://creativecommons.org/licenses/by/2.0/"
BYTE_CAP = 1_700_000_000  # images; metadata is ~0.3 GB, total must stay under 2 GB
N_FINAL = 3000
SPLIT_SIZES = {"train": 2100, "val": 450, "test": 450}

# ---- label rules (matched as whole words against label display names) ----
PLANT = """leaf leaves plant plants tree trees crop crops vegetable vegetables potato potatoes flower flowers
fruit fruits herb herbs shrub shrubs bush vine vines blossom petal palm pine forest jungle woodland rainforest
garden gardening agriculture farm farming plantation orchard vineyard paddy meadow lawn grass grassland pasture
field moss fern cactus succulent houseplant flora botany vegetation bamboo rose tulip daisy orchid sunflower lily
tomato apple banana lemon lime berry berries grape melon watermelon mango pineapple peach pear cherry strawberry
citrus coconut avocado lettuce cabbage spinach carrot onion garlic pepper cucumber pumpkin squash broccoli
cauliflower bean beans pea peas corn maize wheat rice cereal salad produce vegan vegetarian twig branch foliage
bouquet floristry annual perennial groundcover seedling sapling""".split()
ADULT_VIOLENT = """weapon weapons gun guns firearm rifle pistol shotgun knife dagger sword blood war warfare
military soldier army troop violence fight fighting boxing wrestling combat martial bikini swimwear swimsuit
underwear lingerie brassiere undergarment nude nudity barechested chest thigh abdomen buttock buttocks sexy
pin-up corpse dead death injury wound hunting riot execution ammunition explosion""".split()
# grass and wood are hard negatives: for those two ONLY these labels are tolerated (leaf, crop, vegetable,
# potato, flower, fruit, tree and everything else stay blocked)
GRASS_WOOD_OK = {"plant", "plants", "grass", "grassland", "lawn", "meadow", "vegetation"}

# category -> display names (needs one human-verified positive). Order = priority.
HARD = {
    "soil": ["Soil"],
    "ground": ["Mud", "Sand", "Dirt road", "Gravel"],
    "grass": ["Grass", "Lawn"],
    "wood": ["Wood", "Plank", "Hardwood", "Wood stain"],
    "hands": ["Hand", "Finger", "Thumb"],
}
MAIN = {
    "vehicle": ["Vehicle", "Car", "Truck", "Bus", "Motorcycle", "Bicycle", "Train", "Airplane", "Boat"],
    "building": ["Building", "Architecture", "House", "Skyscraper"],
    "indoor": ["Room", "Furniture", "Interior design", "Kitchen", "Bedroom", "Office"],
    "animal": ["Animal", "Dog", "Cat", "Bird", "Mammal", "Horse", "Fish"],
    "food": ["Food", "Dish", "Baked goods", "Dessert", "Meal"],
    "object": ["Tool", "Electronics", "Electronic device", "Toy", "Book", "Musical instrument", "Footwear",
               "Bottle", "Clock", "Computer"],
    "people": ["Person", "Crowd", "Man", "Woman"],
}
QUOTA = {"soil": 75, "ground": 75, "grass": 75, "wood": 75, "hands": 75,  # candidates (target 60 each)
         "vehicle": 460, "building": 460, "indoor": 460, "animal": 460, "food": 340, "object": 460, "people": 460}
TARGET = {"soil": 60, "ground": 60, "grass": 60, "wood": 60, "hands": 60,
          "vehicle": 400, "building": 400, "indoor": 400, "animal": 400, "food": 300, "object": 400, "people": 400}


def _rows(name):
    with open(META / name, newline="", encoding="utf-8") as fh:
        yield from csv.DictReader(fh)


def select():
    names = {r["LabelName"]: r["DisplayName"] for r in _rows("oidv7-class-descriptions.csv")}
    words = {k: set(re.findall(r"[a-z\-]+", v.lower())) for k, v in names.items()}
    plant, adult = set(PLANT), set(ADULT_VIOLENT)
    plant_words = {k: w & plant for k, w in words.items() if w & plant}
    bad_adult = {k for k, w in words.items() if w & adult}

    human, blocked_hits, adult_hit = collections.defaultdict(set), collections.defaultdict(set), set()
    for f in ("oidv7-val-annotations-human-imagelabels.csv", "oidv7-test-annotations-human-imagelabels.csv"):
        for r in _rows(f):
            if float(r["Confidence"]) < 0.5:
                continue
            i, lab = r["ImageID"], r["LabelName"]
            human[i].add(names.get(lab, ""))
            blocked_hits[i] |= plant_words.get(lab, set())
            if lab in bad_adult:
                adult_hit.add(i)
    for f in ("oidv7-val-annotations-machine-imagelabels.csv", "oidv7-test-annotations-machine-imagelabels.csv"):
        for r in _rows(f):
            if float(r["Confidence"]) < 0.3:
                continue
            i, lab = r["ImageID"], r["LabelName"]
            blocked_hits[i] |= plant_words.get(lab, set())
            if lab in bad_adult:
                adult_hit.add(i)

    info = {}
    for f in ("validation-images-with-rotation.csv", "test-images-with-rotation.csv"):
        for r in _rows(f):
            info[r["ImageID"]] = r

    pools = collections.defaultdict(list)
    for i, labs in human.items():
        r = info.get(i)
        if r is None or r["License"] != CC_BY_2 or i in adult_hit:
            continue
        for cat, wanted in list(HARD.items()) + list(MAIN.items()):
            if labs & set(wanted):
                hits = blocked_hits[i]
                if cat in ("grass", "wood"):
                    hits = hits - GRASS_WOOD_OK
                if not hits:
                    pools[cat].append(i)
                    break  # one category per image
    rng = random.Random(SEED)
    chosen = []
    print("category  eligible  chosen")
    for cat in list(HARD) + list(MAIN):
        ids = sorted(pools[cat])
        rng.shuffle(ids)
        take = ids[: QUOTA[cat]]
        print(f"{cat:9s} {len(ids):8d} {len(take):7d}")
        for i in take:
            r = info[i]
            chosen.append({"id": i, "split_oi": r["Subset"], "category": cat, "license": r["License"],
                           "author": r["Author"], "title": r["Title"], "landing_url": r["OriginalLandingURL"],
                           "original_url": r["OriginalURL"], "rotation": r["Rotation"] or "0"})
    with open(RAW / "candidates.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(chosen[0]))
        w.writeheader()
        w.writerows(chosen)
    print("candidates:", len(chosen))


def candidates():
    with open(RAW / "candidates.csv", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def download():
    CAND.mkdir(parents=True, exist_ok=True)
    rows = candidates()
    total = [sum(p.stat().st_size for p in CAND.glob("*.jpg"))]

    def get(r):
        assert re.fullmatch(r"[0-9a-f]{16}", r["id"]) and r["split_oi"] in ("validation", "test"), r["id"]
        dst = CAND / f"{r['id']}.jpg"
        if dst.exists():
            return "have"
        if total[0] > BYTE_CAP:
            return "cap"
        url = f"https://open-images-dataset.s3.amazonaws.com/{r['split_oi']}/{r['id']}.jpg"
        for _ in range(3):
            try:
                data = urllib.request.urlopen(url, timeout=60).read()
                if data[:2] != b"\xff\xd8":
                    return "not-jpeg"
                dst.write_bytes(data)
                total[0] += len(data)
                return "ok"
            except Exception as e:  # noqa: BLE001 - count failures, retry
                err = type(e).__name__
        return "fail " + err

    with ThreadPoolExecutor(12) as ex:
        res = list(ex.map(get, rows))
    print(collections.Counter(res))
    print(f"images on disk: {total[0] / 1e9:.2f} GB")


def _phash_int(img):
    import imagehash
    return int(str(imagehash.phash(img)), 16)


def usable():
    """Candidates that decode, have shorter side >= 224 and are not exact/near duplicates."""
    kept, seen_md5, hashes, drop = [], set(), [], collections.Counter()
    for r in candidates():
        p = CAND / f"{r['id']}.jpg"
        if not p.exists():
            drop["missing"] += 1
            continue
        try:
            raw = p.read_bytes()
            im = Image.open(p)
            if min(im.size) < 224:
                drop["short side < 224"] += 1
                continue
            im.draft("RGB", (512, 512))
            h = _phash_int(im.convert("RGB"))
        except Exception:  # noqa: BLE001
            drop["unreadable"] += 1
            continue
        md5 = hashlib.md5(raw).hexdigest()
        if md5 in seen_md5:
            drop["exact duplicate"] += 1
        elif any(bin(h ^ o).count("1") <= 8 for o in hashes):
            drop["near duplicate (pHash <= 8)"] += 1
        else:
            seen_md5.add(md5)
            hashes.append(h)
            kept.append(r)
    return kept, drop


def load_rgb(r, draft=None):
    """Open a candidate, applying the rotation recorded by Open Images (degrees counter-clockwise)."""
    im = Image.open(CAND / f"{r['id']}.jpg")
    if draft:
        im.draft("RGB", (draft, draft))
    im = ImageOps.exif_transpose(im).convert("RGB")
    rot = int(float(r["rotation"]))
    if rot:
        im = im.rotate(rot, expand=True)
    return im


def sheets(out_dir):
    kept, drop = usable()
    print("usable:", len(kept), "dropped:", dict(drop))
    with open(RAW / "usable_ids.json", "w") as fh:
        json.dump([r["id"] for r in kept], fh)
    T, per = 128, 100
    for s in range(0, len(kept), per):
        sheet = Image.new("RGB", (10 * T, 10 * T), "white")
        d = ImageDraw.Draw(sheet)
        for n, r in enumerate(kept[s:s + per]):
            im = load_rgb(r, draft=256)
            im.thumbnail((T, T))
            x, y = (n % 10) * T, (n // 10) * T
            sheet.paste(im, (x, y))
            d.rectangle([x, y, x + 30, y + 10], fill="white")
            d.text((x + 2, y), str(s + n), fill="black")
        sheet.save(f"{out_dir}/sheet_{s // per:02d}.jpg", quality=80)
    print("sheets:", (len(kept) + per - 1) // per)


# Sheet numbers removed after looking at every contact sheet: swimwear / partial nudity / lingerie, weapons and
# military, fights, surgery / injuries / human remains, dead animals, plant-dominated photos.
REVIEW_REMOVED = [
    3, 5, 14, 31, 158, 189, 206, 214, 217, 218, 302, 316, 336, 339, 346, 357, 359, 463,
    681, 734, 787, 789, 994, 1003, 1082, 1123, 1213, 1236, 1254, 1383, 1548, 1668,
    1721, 1768, 1787, 1791, 1794, 1795, 1818, 1863, 1871, 1910, 1911, 1946, 1949, 1957, 1960, 1982, 1983, 1994,
    2008, 2011, 2024, 2047, 2058, 2079, 2098, 2113, 2130, 2155, 2159, 2169, 2181, 2185, 2186, 2191, 2197, 2225,
    2761, 2768, 2810, 2822, 2883, 3015, 3038, 3066, 3097, 3098, 3139, 3144, 3207, 3210, 3216, 3222, 3232, 3242,
    3274, 3277, 3295, 3298, 3316, 3344, 3385, 3437, 3443, 3446, 3454, 3456, 3461, 3464,
]
SPLITS_3CLASS = ROOT / "data" / "splits_3class.csv"  # backup: the EB/Healthy/LB rows, never edited


def finalize():
    import shutil

    by_id = {r["id"]: r for r in candidates()}
    with open(RAW / "usable_ids.json") as fh:
        ids = json.load(fh)
    removed = {ids[i] for i in REVIEW_REMOVED}
    (RAW / "removed_by_review.txt").write_text("\n".join(sorted(removed)) + "\n")
    pools = collections.defaultdict(list)
    for i in ids:
        if i not in removed:
            pools[by_id[i]["category"]].append(by_id[i])

    rng = random.Random(SEED)
    picked = []  # (row, split): 70/15/15 inside every category, so each split has the same mix
    print("category  available  used")
    for cat, n in TARGET.items():
        pool = pools[cat]
        rng.shuffle(pool)
        take = pool[:n]
        print(f"{cat:9s} {len(pool):8d} {len(take):6d}")
        n_train, n_val = round(len(take) * 0.70), round(len(take) * 0.15)
        picked += [(r, "train" if k < n_train else "val" if k < n_train + n_val else "test")
                   for k, r in enumerate(take)]
    assert len(picked) == N_FINAL, len(picked)
    rng.shuffle(picked)  # so the file number says nothing about category or split

    FINAL.mkdir(parents=True, exist_ok=True)
    out_dir = ROOT / "data" / "resized_trim" / "Other"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(SPLITS_3CLASS, newline="") as fh:
        next_cluster = max(int(r["cluster_id"]) for r in csv.DictReader(fh)) + 1
    new_rows, sources = [], []
    for k, (r, split) in enumerate(picked, start=1):
        name = f"other ({k}).jpg"
        shutil.copyfile(CAND / f"{r['id']}.jpg", FINAL / name)  # original bytes
        im = load_rgb(r)
        s = 256 / min(im.size)
        if s < 1:  # never upscale
            im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
        im.save(out_dir / name, "JPEG", quality=90)
        new_rows.append([f"data/other_raw/Other/{name}", "Other", next_cluster + k - 1, split])
        sources.append({"file_name": name, "source": "Open Images V7", "source_id": f"{r['split_oi']}/{r['id']}",
                        "url": r["landing_url"], "original_url": r["original_url"], "licence": r["license"],
                        "author": r["author"], "title": r["title"], "category": r["category"], "split": split})

    # splits.csv = the untouched 3-class bytes + the Other rows (safe to run again)
    SPLITS_CSV.write_bytes(SPLITS_3CLASS.read_bytes())
    with open(SPLITS_CSV, "a", newline="") as fh:
        csv.writer(fh).writerows(new_rows)
    with open(ROOT / "data" / "other_sources.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sources[0]))
        w.writeheader()
        w.writerows(sources)

    # contact sheet of 24 random Other images, for a human check
    T = 224
    sheet = Image.new("RGB", (6 * T, 4 * T), "white")
    for n, p in enumerate(random.Random(SEED).sample(sorted(out_dir.glob("*.jpg")), 24)):
        im = Image.open(p)
        im.thumbnail((T, T))
        sheet.paste(im, ((n % 6) * T, (n // 6) * T))
    sheet.save(ROOT / "data" / "review" / "other_grid.jpg", quality=90)
    print("done:", len(new_rows), "Other images")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "select":
        select()
    elif cmd == "download":
        download()
    elif cmd == "sheets":
        sheets(sys.argv[2])
    elif cmd == "finalize":
        finalize()
    else:
        raise SystemExit(f"unknown step {cmd}")
