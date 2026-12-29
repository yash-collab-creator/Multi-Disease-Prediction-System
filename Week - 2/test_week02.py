"""Independent tests of persisted Week 02 preparation; no model training."""
import sys,json,unittest,importlib.util
from pathlib import Path
import pandas as pd,numpy as np,joblib
ROOT = Path(__file__).resolve().parent
SCRIPTS=ROOT/'scripts'
sys.path.insert(0,str(SCRIPTS))

def load_script(name):
    path=SCRIPTS/f'{name}.py'
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load {path}')
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module

source_parsing=load_script('source_parsing')
prepare_week02=load_script('prepare_week02')
MODULES,SPLITS=prepare_week02.MODULES,prepare_week02.SPLITS
schema_info,reconstruct=prepare_week02.schema_info,prepare_week02.reconstruct
fit_state=prepare_week02.fit_state
make_preprocessor=prepare_week02.make_preprocessor
independent_train_verify=prepare_week02.independent_train_verify
check_value=source_parsing.check_value
OUT=ROOT

class Week02Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report=json.loads((OUT/'reports'/'week02_verification.json').read_text())['modules']
        cls.data={m:reconstruct(m,schema_info(m))[0] for m in MODULES}
        cls.audit=pd.read_csv(OUT/'reports'/'clinical_field_audit.csv')
    def load(self,m):
        out=OUT/'prepared'/m
        return joblib.load(out/'preprocessor.joblib'),json.loads((out/'preprocessor_metadata.json').read_text())
    def test_source_split_memberships_unchanged(self):
        for m in MODULES:
            for sp in SPLITS:
                actual = self.data[m][sp]

                previous = pd.read_csv(
                    ROOT / 'baseline' / m / f'{sp}_clean.csv'
                )

                self.assertEqual(
                    actual.source_row_id.tolist(),
                    previous.source_row_id.tolist()
                )

                self.assertEqual(
                    actual.target.tolist(),
                    previous.target.tolist()
                )
    def test_train_only_fit_statistics_independent(self):
        for m in MODULES:
            pre,meta=self.load(m)
            names=meta['raw_feature_order'];schema=schema_info(m)
            numeric=[f['name'] for f in schema['features'] if f['type']=='number']
            cat=[f['name'] for f in schema['features'] if f['type']=='category']
            tr=self.data[m]['train']
            self.assertEqual(meta['training_row_ids'],tr.source_row_id.tolist())
            st=independent_train_verify(pre,tr[names],numeric,cat)
            self.assertEqual(st,meta['fitted_parameters'])
    def test_output_matrix_shapes_names_labels_and_finiteness(self):
        expected={'diabetes':8,'heart_disease':28,'kidney_disease':48,'liver_disease':11}
        for m in MODULES:
            pre,meta=self.load(m);names=meta['transformed_feature_order'];out=OUT/'prepared'/m
            self.assertEqual(len(names),expected[m])
            self.assertEqual(len(names),len(set(names)))
            self.assertEqual(names,pre.get_feature_names_out().tolist())
            self.assertEqual(names,pd.read_csv(out/'feature_lineage.csv').output_feature.tolist())
            for sp in SPLITS:
                x=pd.read_csv(out/f'{sp}.csv')
                self.assertEqual(list(x.columns),names+['target'])
                self.assertEqual(x.shape,(len(self.data[m][sp]),expected[m]+1))
                self.assertTrue(np.isfinite(x.to_numpy()).all())
                self.assertEqual(x.target.tolist(),self.data[m][sp].target.tolist())
                y=pre.transform(self.data[m][sp][meta['raw_feature_order']])
                np.testing.assert_allclose(x[names],y,rtol=1e-13,atol=1e-13)
    def test_holdout_canary_transform_does_not_modify_state(self):
        for m in MODULES:
            pre,meta=self.load(m);schema=schema_info(m)
            numeric=[f['name'] for f in schema['features'] if f['type']=='number']
            cat=[f['name'] for f in schema['features'] if f['type']=='category']
            names=meta['raw_feature_order'];state=fit_state(pre,numeric,cat)
            tr=self.data[m]['train'][names];original=pre.transform(tr)
            for sp in ('validation','test'):
                df=self.data[m][sp][names].copy()
                for k in numeric:df[k]=1e7
                for k in cat:df[k]='__UNSEEN_TEST__'
                x=pre.transform(df)
                self.assertEqual(x.shape,(len(df),len(meta['transformed_feature_order'])))
                self.assertTrue(np.isfinite(x).all())
                lineage=pd.read_csv(OUT/'prepared'/m/'feature_lineage.csv')
                for k in cat:self.assertTrue(np.all(x[:,lineage.source_feature==k]==0))
            self.assertEqual(state,fit_state(pre,numeric,cat))
            np.testing.assert_array_equal(original,pre.transform(tr))
    def test_fresh_pipeline_factory_unfitted(self):
        for m in MODULES:
            pre=make_preprocessor(schema_info(m))
            self.assertFalse(hasattr(pre,'transformers_'))
    def test_raw_missing_audit_and_zero_semantics(self):
        self.assertEqual(len(self.audit),55)
        self.assertEqual(int((self.audit.type=='category').sum()),22)
        self.assertEqual(int(self.audit.raw_missing_total.sum()),1674)
        self.assertEqual(int(self.audit.raw_invalid_values.sum()),0)
        for m in MODULES:
            sub=self.audit[self.audit.module==m]
            self.assertEqual(int(sub.retained_missing_total.sum()),sum(int(self.data[m][sp].drop(columns=['source_row_id','target']).isna().sum().sum()) for sp in SPLITS))
        f={v['name']:v for v in schema_info('diabetes')['features']}
        self.assertEqual(check_value('0',f['preg']),('valid',0.0))
        self.assertEqual(check_value('0',f['insu']),('zero_missing',None))
        ck={v['name']:v for v in schema_info('kidney_disease')['features']}
        self.assertEqual(check_value('0',ck['al']),('valid',0.0))
        self.assertEqual(check_value('0',ck['su']),('valid',0.0))
        self.assertEqual(check_value(' yes\t',ck['dm']),('valid','yes'))
    def test_unit_uncertainty_preserved(self):
        for name in ('TB','DB','Alkphos','Sgpt','Sgot','TP','ALB'):
            a=self.audit[(self.audit.module=='liver_disease')&(self.audit.feature==name)].iloc[0]
            self.assertEqual(a.unit_status,'unspecified')
            self.assertEqual(a.source_unit_or_policy,'source-native')
        for name in ('hemo','pcv'):
            a=self.audit[(self.audit.module=='kidney_disease')&(self.audit.feature==name)].iloc[0]
            self.assertIn(a.unit_status,['unspecified','ambiguous'])
    def test_category_audit_completeness(self):
        rows=pd.read_csv(OUT/'reports'/'categorical_raw_value_audit.csv')
        for (m,k),g in rows.groupby(['module','feature']):
            self.assertEqual(g.source_count.sum(),self.report[m]['source_rows'])
            self.assertTrue(set(g.status)<= {'valid','missing','zero_missing'})
        self.assertEqual(rows[['module','feature']].drop_duplicates().shape[0],22)
if __name__=='__main__':unittest.main()
