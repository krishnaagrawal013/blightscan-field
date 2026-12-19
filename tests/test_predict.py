"""Tests for src/predict.py. Validation photos only.

    python -m unittest tests.test_predict -v
"""
import csv
import io
import unittest

from PIL import Image
from torch.utils.data import DataLoader, Subset

from src import predict
from src.data import CLASSES, ROOT, BlightDataset, EvalCrops, collate_crops, get_norm, read_splits, resized_path
from src.eval import predict_images

ORIENTATION = 0x0112  # the EXIF tag phones use to say "turn me before showing"


def image_size(path):
    with Image.open(path) as im:
        return im.size


def load(path):
    """Open a photo completely and close the file."""
    with Image.open(path) as im:
        im.load()
        return im


def pick_val_rows():
    """10 val photos covering all classes, wide ones (3 crops) included. Returns their indices in the val split."""
    rows = read_splits("val")
    want = {"EB": 3, "Healthy": 2, "LB": 3, "Other": 2}
    picked, wide_wanted = [], dict.fromkeys(want, 1)  # one wide photo per class first
    for wide_pass in (True, False):
        for i, r in enumerate(rows):
            c = r["class"]
            if i in picked or sum(rows[j]["class"] == c for j in picked) >= want[c]:
                continue
            if wide_pass:
                w, h = image_size(resized_path(r["image_path"]))
                if not (wide_wanted[c] and max(w, h) / min(w, h) > 1.5):
                    continue
                wide_wanted[c] = 0
            picked.append(i)
    return picked


class PredictTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = predict.load_model()
        cls.rows = read_splits("val")

    def test_model_is_loaded_once(self):
        self.assertIs(predict.load_model(), self.model)

    def test_agrees_with_score_multi_crop(self):
        picked = pick_val_rows()
        self.assertEqual(len(picked), 10)
        # exactly what score.py does in multi mode: dataset -> EvalCrops -> predict_images
        ds = BlightDataset("val", transform=EvalCrops("multi", *get_norm("imagenet")))
        out = predict_images(self.model, DataLoader(Subset(ds, picked), batch_size=4, collate_fn=collate_crops), "cpu")
        print()
        for k, i in enumerate(picked):
            r = self.rows[i]
            res = predict.predict_image(load(resized_path(r["image_path"])))
            score_class = CLASSES[int(out["y_pred"][k])]
            print(f"  true {r['class']:7s} score.py {score_class:7s} predict {res['top_class']:7s} "
                  f"p={res['top_prob']:.3f} crops={int(out['n_crops'][k])} answer={res['answer']}")
            self.assertEqual(res["top_class"], score_class)
            for j, c in enumerate(CLASSES):
                self.assertAlmostEqual(res["probs"][c], float(out["probs"][k][j]), places=4)
        self.assertGreater(int((out["n_crops"] == 3).sum()), 0)

    def test_original_files_match_stored_copies(self):
        """A full-size ORIGINAL photo (one that had no black bars) goes through prepare()'s own resize and
        must give the same answer as the stored 256 px copy."""
        with open(ROOT / "data" / "trim_log.csv", newline="") as fh:
            big = [r["image_path"] for r in csv.DictReader(fh)
                   if r["split"] == "val" and r["trimmed"] == "0" and min(int(r["orig_w"]), int(r["orig_h"])) > 300]
        picked = big[:: max(1, len(big) // 40)]
        picked.append("data/pldd_up/EB/early-blight (864).jpg")  # borderline: differs without the JPEG step
        self.assertGreater(len(picked), 0)
        gaps = []
        for path in picked:
            a = predict.predict_image(load(ROOT / path))
            b = predict.predict_image(load(resized_path(path)))
            self.assertEqual(a["top_class"], b["top_class"], path)
            gaps.append(max(abs(a["probs"][c] - b["probs"][c]) for c in CLASSES))
        print(f"\n  {len(picked)} originals: largest probability difference {max(gaps):.3f}")
        self.assertLess(max(gaps), 1e-4)

    def test_exif_rotated_copy_gives_same_answer(self):
        # a wide photo, so a wrong rotation would also move the 3 crops
        path = next(p for p in (resized_path(self.rows[i]["image_path"]) for i in pick_val_rows())
                    if image_size(p)[0] / image_size(p)[1] > 1.5)
        upright = load(path).convert("RGB")
        # store the pixels turned 90 degrees anticlockwise and tag them "orientation 6" (= turn 90 clockwise)
        exif = Image.Exif()
        exif[ORIENTATION] = 6
        buf = io.BytesIO()
        upright.transpose(Image.ROTATE_90).save(buf, "PNG", exif=exif)  # PNG: no pixel changes
        rotated = Image.open(io.BytesIO(buf.getvalue()))
        self.assertEqual(rotated.size, upright.size[::-1])
        self.assertEqual(rotated.getexif()[ORIENTATION], 6)
        a, b = predict.predict_image(upright), predict.predict_image(rotated)
        self.assertEqual((a["top_class"], a["answer"]), (b["top_class"], b["answer"]))
        for c in CLASSES:
            self.assertAlmostEqual(a["probs"][c], b["probs"][c], places=5)

    def test_not_sure_rule(self):
        self.assertTrue(predict.is_not_sure("LB", 0.69, 0.10, 0.7, 0.5))     # below T1
        self.assertTrue(predict.is_not_sure("LB", 0.72, 0.28, 0.7, 0.5))     # margin too small
        self.assertFalse(predict.is_not_sure("Other", 0.72, 0.28, 0.7, 0.5))  # margin rule skips Other
        self.assertTrue(predict.is_not_sure("Other", 0.69, 0.10, 0.7, 0.5))  # T1 still applies
        self.assertFalse(predict.is_not_sure("EB", 0.90, 0.05, 0.7, 0.5))


if __name__ == "__main__":
    unittest.main()
