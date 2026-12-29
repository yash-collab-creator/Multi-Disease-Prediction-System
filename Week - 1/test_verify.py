import csv
import importlib.util
import json
import tempfile
from unicodedata import name
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("verify_datasets", ROOT/"scripts"/"verify_datasets.py")
assert spec is not None
assert spec.loader is not None
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)

class TestWeek01(unittest.TestCase):
    def schema(self, name):
        return json.loads(
            (ROOT / "schemas.json").read_text(encoding="utf-8")
        )[name]
    def test_patient_record_audit(self):
        expected = {"diabetes": (768,500,268), "heart_disease": (303,164,139),
                    "kidney_disease": (400,150,250), "liver_disease": (583,167,416)}
        for module, (count,neg,pos) in expected.items():
            with self.subTest(module=module):
                s=self.schema(module)
                r=v.audit_table(s,ROOT/"datasets"/module/s["file"])
                self.assertEqual((r["rows"],r["binary_label_counts"]["0"],r["binary_label_counts"]["1"]),(count,neg,pos))
                self.assertEqual(r["missing_targets"]+r["invalid_targets"]+r["malformed_rows"],0)
    def test_zero_values(self):
        s=self.schema("diabetes")
        self.assertEqual(v.check_value("0",s["features"][0]),("valid",0.0))
        self.assertEqual(v.check_value("0",s["features"][1]),("zero_missing",None))
    def test_literal_tabs(self):
        self.assertEqual(v.normalize("ckd\\t"),"ckd")
        self.assertEqual(v.normalize("\tno"),"no")
    def test_missing_image_folder(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(v.audit_images(self.schema("brain_tumor"),Path(d))["status"],"MISSING")
    def test_image_duplicate_and_corruption(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            r=Path(d)
            for split in ("train","val","test"):
                for label in ("NORMAL","PNEUMONIA"):
                    folder=r/"chest_xray"/split/label
                    folder.mkdir(parents=True)
                    Image.new("RGB",(5,5),(10,10,10) if label=="NORMAL" else (20,20,20)).save(folder/"x.png")
            (r/"chest_xray"/"train"/"NORMAL"/"bad.png").write_bytes(b"not an image")
            report=v.audit_images(self.schema("pneumonia"),r)
            self.assertEqual(report["decoded_images"],6)
            self.assertEqual(report["decoded_rgb_duplicate_stats"]["cross_split_groups"],2)
            self.assertEqual(len(report["corrupt_images"]),1)
            self.assertEqual(report["status"],"AUDITED_ISSUES")

if __name__ == "__main__":
    unittest.main()
