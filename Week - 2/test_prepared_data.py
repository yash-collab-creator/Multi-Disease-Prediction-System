import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"

sys.path.insert(0, str(SCRIPTS))

from prepare_images import (  # pyright: ignore[reportMissingImports]
    pneumonia_proxy,
    near_hash_pairs,
    verify_near_candidates,
    validate_manifest
)

from prepare_tabular import parse_target  # pyright: ignore[reportMissingImports]


class PreparedDataTests(unittest.TestCase):

    def test_tabular_completeness_and_count(self):
        report = json.loads(
            (ROOT / 'reports' / 'tabular_preparation.json').read_text()
        )

        for m, r in report.items():
            with self.subTest(module=m):
                counts = 0
                cols = None
                rowsets = []
                signatures = []

                for sp in ('train', 'validation', 'test'):

                    out = ROOT / 'baseline' / m

                    df = pd.read_csv(out / f'{sp}.csv')
                    raw = pd.read_csv(out / f'{sp}_clean.csv')

                    self.assertEqual(len(df), len(raw))
                    self.assertEqual(
                        len(df), r['splits'][sp]['rows']
                    )
                    self.assertEqual(set(df.target), {0, 1})
                    self.assertNotIn('source_row_id', df.columns)
                    self.assertTrue(
                        np.isfinite(df.to_numpy(dtype=float)).all()
                    )

                    if cols is None:
                        cols = list(df.columns)

                    self.assertEqual(cols, list(df.columns))

                    counts += len(df)
                    rowsets.append(set(raw.source_row_id))

                    signatures.append(set(
                        tuple(None if pd.isna(v) else v for v in row)
                        for row in raw.drop(
                            columns=['source_row_id', 'target']
                        ).itertuples(index=False, name=None)
                    ))

                self.assertEqual(counts, r['retained_rows'])
                self.assertEqual(
                    counts + r['excluded_rows'],
                    r['source_rows']
                )

                for a, b in [(0, 1), (0, 2), (1, 2)]:
                    self.assertFalse(rowsets[a] & rowsets[b])
                    self.assertFalse(signatures[a] & signatures[b])

    def test_preprocessors_train_only(self):
        report = json.loads(
            (ROOT / 'reports' / 'tabular_preparation.json').read_text()
        )

        for m in report:
            out = ROOT / 'baseline' / m

            meta = json.loads(
                (out / 'preprocessor_metadata.json').read_text()
            )

            tr = pd.read_csv(out / 'train_clean.csv')

            self.assertEqual(
                set(meta['fit_row_ids']),
                set(tr.source_row_id)
            )

            pre = joblib.load(out / 'preprocessor.joblib')

            medians = tr[meta['numeric_columns']].median().to_numpy()

            np.testing.assert_allclose(
                pre.named_transformers_['numeric']
                .named_steps['impute'].statistics_,
                medians
            )

            categorical_stats = (
                pre.named_transformers_['categorical']
                .named_steps['impute'].statistics_
                if meta['categorical_columns'] else []
            )

            for f, mode in zip(
                meta['categorical_columns'], categorical_stats
            ):
                vals = tr[f].dropna().mode().tolist()

                if isinstance(vals[0], (int, float, np.number)):
                    self.assertIn(
                        float(mode),
                        [float(x) for x in vals]
                    )
                else:
                    self.assertIn(
                        str(mode),
                        [str(x) for x in vals]
                    )

    def test_liver_duplicate_removal(self):
        df = pd.read_csv(
            ROOT / 'baseline' / 'liver_disease' / 'exclusions.csv'
        )

        self.assertEqual(len(df), 13)
        self.assertEqual(
            set(df.reason),
            {'same_label_exact_duplicate'}
        )

        self.assertEqual(parse_target('1', {'1': 1, '2': 0}), 1)
        self.assertEqual(parse_target('2', {'1': 1, '2': 0}), 0)

    def test_image_manifests(self):
        report = json.loads(
            (ROOT / 'reports' / 'image_preparation.json').read_text()
        )

        for m, r in report.items():
            with self.subTest(module=m):

                df = pd.read_csv(
                    ROOT / 'prepared' / m / 'image_manifest.csv'
                )

                exc = pd.read_csv(
                    ROOT / 'prepared' / m / 'exclusions.csv'
                )

                self.assertEqual(len(df), r['retained_images'])
                self.assertEqual(len(exc), r['excluded_images'])
                self.assertEqual(
                    len(df) + len(exc),
                    r['source_images']
                )

                self.assertTrue(df.source_member.is_unique)
                self.assertTrue(df.pixel_sha256.is_unique)

                self.assertFalse(
                    set(df.source_member) & set(exc.source_member)
                )

                for k in [
                    'group_id',
                    'source_subject_hash',
                    'pixel_sha256'
                ]:
                    self.assertTrue(
                        (df.groupby(k).split.nunique() == 1).all()
                    )

                for sp, n in r['splits'].items():
                    part = df[df.split == sp]

                    self.assertEqual(len(part), n['images'])

                    self.assertEqual(
                        part.label.value_counts().sort_index().to_dict(),
                        {int(k): v for k, v in n['classes'].items()}
                    )

                if m == 'brain_tumor':

                    self.assertEqual(set(df.label), {0, 1, 2})
                    self.assertEqual(
                        df.source_subject_hash.nunique(), 233
                    )

                    self.assertTrue(
                        (df[df.source_fold == 1].split == 'test').all()
                    )

                    self.assertTrue(
                        (df[df.source_fold == 2].split == 'validation').all()
                    )

                else:

                    self.assertEqual(set(df.label), {0, 1})

                    self.assertTrue(
                        (df[df.source_split == 'test'].split == 'test').all()
                    )

                    self.assertTrue(
                        (df[df.split == 'test'].source_split == 'test').all()
                    )

                    self.assertEqual(
                        r['perceptual_hash_cross_split_pairs'], 0
                    )

    def test_proxy_parsing_and_near_hash(self):

        self.assertEqual(
            pneumonia_proxy('person001_bacteria_001.jpeg'),
            'person:1'
        )

        self.assertEqual(
            pneumonia_proxy('person1_virus_4.jpeg'),
            'person:1'
        )

        self.assertEqual(
            pneumonia_proxy('NORMAL2-IM-0007-0001.jpeg'),
            pneumonia_proxy('IM-7-0009.jpeg')
        )

        thumb = np.arange(4096, dtype=np.int32) % 256

        records = [
            {'dhash_int': 0, 'thumb': thumb},
            {'dhash_int': 1, 'thumb': thumb.copy()},
            {'dhash_int': 2, 'thumb': 255 - thumb}
        ]

        candidates = near_hash_pairs(records)

        self.assertEqual(len(candidates), 3)

        self.assertEqual(
            verify_near_candidates(records, candidates),
            {(0, 1)}
        )


if __name__ == '__main__':
    unittest.main()