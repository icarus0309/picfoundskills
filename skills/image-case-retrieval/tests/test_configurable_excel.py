import csv,json,os,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import openpyxl
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import pipeline as p
from providers import CompatibleAPI,load_vision_config,request_profile,apply_request_profile
from budgeted_review import sealed
from initialize_evidence import initialize
from run_excel_labeling import read_cases,run,split_fids
from evidence_search import standard_result
from lexical_facts import family_inventory
from weighted_retrieval import sha

class ConfigurableExcelTests(unittest.TestCase):
    def test_generic_transport_does_not_send_vendor_extensions_and_options_change_cache(self):
        payload=apply_request_profile({'model':'any-vlm','messages':[],'max_tokens':1200},request_profile({'provider':'openai','request_options':{'max_tokens':None,'max_completion_tokens':512}}))
        self.assertNotIn('thinking',payload);self.assertNotIn('enable_thinking',payload)
        self.assertNotIn('max_tokens',payload);self.assertEqual(payload['max_completion_tokens'],512)
        with self.assertRaises(ValueError):request_profile({'request_options':{'messages':[]}})
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);saved=[]
            class Reply:
                def __enter__(self):return self
                def __exit__(self,*a):pass
                def read(self):return json.dumps({'choices':[{'finish_reason':'stop','message':{'content':'{"ok":true}'}}]}).encode()
            def http(req,**kwargs):saved.append(json.loads(req.data));return Reply()
            with patch('urllib.request.urlopen',http):
                for tokens in [10,20,20]:
                    client=CompatibleAPI(root,'fixture','https://model.example/v1','other-model',provider='openai',request_options={'max_tokens':tokens})
                    self.assertTrue(client.call('fixture','data')['ok'])
            self.assertEqual(len(saved),2);self.assertEqual([r['max_tokens'] for r in saved],[10,20])

    def fixture(self,root):
        data=root/'data';data.mkdir();gallery=root/'gallery';gallery.mkdir()
        book=openpyxl.Workbook();s=book.active;s.append(['用例编号','原始Query','高权重预期fid']);s.append(['001','动物','DO_NOT_SEND_ANSWER']);s.append(['002','另一问题','SECRET_REFERENCE']);inputfile=root/'input.xlsx';book.save(inputfile);book.close()
        book=openpyxl.Workbook();s=book.active;s.append(['fid','fileName','fileSize']);s.append(['fixture-fid','a.jpg',1]);book.save(data/'ES_byFileType_user10_20261117170358.xlsx');book.close()
        inv={'images':[dict(id='a',path='a.jpg',size=1,mtime_ns=1)]}
        p.write_json(gallery/'inventory.json',inv);p.write_json(gallery/'weighted_docs.json',{'a':{'summary':'fixture'}})
        p.write_json(gallery/'gallery.json',dict(inventory=family_inventory(inv),docs_sha256=sha(gallery/'weighted_docs.json'),index='fixture'))
        (root/'key').write_text('fixture')
        for name in ['llm','vlm']:p.write_json(root/(name+'.json'),dict(base_url='https://different.example/v1',model=name+'-custom',provider='openai',key_file='key'))
        return SimpleNamespace(input=inputfile,data_root=data,gallery=gallery,llm_config=root/'llm.json',vlm_config=root/'vlm.json',out=root/'out',model=None,text_model=root/'bge',clip_model=root/'clip',text_index=None,clip_index=None,vlm_workers=1,allow_gallery_update=True)

    def test_excel_blind_input_ranked_export_and_completed_resume_without_calls(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);args=self.fixture(root);calls=[]
            def fake(a):
                queries=p.read_json(a.queries);calls.append(queries)
                self.assertNotIn('DO_NOT_SEND_ANSWER',json.dumps(queries));self.assertNotIn('SECRET_REFERENCE',json.dumps(queries))
                snap=dict(queries=queries,features='fixture',model='fixture',rows={q:[dict(image='a',score=1)] for q in queries})
                standard_result(a.gallery,snap,{q:dict(items=['a'] if q=='001' else []) for q in queries},a.out/'result',{})
                return a.out/'result'
            output=run(args,search_runner=fake);self.assertEqual(len(calls),1)
            self.assertEqual(set(calls[0]),{'001','002'})
            self.assertEqual(run(args,search_runner=lambda a:self.fail('Completed run called inference')),output)
            book=openpyxl.load_workbook(output,data_only=True);s=book.active
            self.assertEqual(s.cell(2,3).value,'DO_NOT_SEND_ANSWER');self.assertEqual(s.cell(1,4).value,'fid返回列表')
            self.assertEqual(s.cell(2,4).value,'fixture-fid');self.assertIsNone(s.cell(3,4).value)
            self.assertEqual(s.cell(3,5).value,'已完成');book.close()
            recipe=sealed(args.out/'runtime/recipe.json');self.assertEqual(recipe['text']['model'],'llm-custom');self.assertEqual(recipe['vision']['model'],'vlm-custom')
            self.assertEqual(recipe['calibration_status'],'unvalidated_model_or_endpoint_transfer')

    def test_failure_is_not_empty_success_and_preserves_unstarted_cases(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.fixture(Path(d));a.batch_size=1
            def fail(_):raise RuntimeError('Provider HTTP 403')
            with self.assertRaises(RuntimeError):run(a,search_runner=fail)
            book=openpyxl.load_workbook(a.out/'标注结果.xlsx',data_only=True);s=book.active
            self.assertEqual(s.cell(2,5).value,'失败');self.assertEqual(s.cell(3,5).value,'待处理');book.close()
            self.assertFalse((a.out/'completion.json').exists())

    def test_config_environment_credential_and_model_change_rejects_same_runtime(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=self.fixture(root)
            p.write_json(root/'env.json',dict(base_url='https://host.example/v1',model='free-choice',api_key_env='PICFOUND_TEST_KEY',provider='openai'))
            with patch.dict(os.environ,{'PICFOUND_TEST_KEY':'secret-fixture'}):self.assertEqual(load_vision_config(root/'env.json')[1],'secret-fixture')
            initialize(a.llm_config,a.vlm_config,a.out)
            conf=p.read_json(a.vlm_config);conf['model']='changed';p.write_json(a.vlm_config,conf)
            with self.assertRaises(ValueError):initialize(a.llm_config,a.vlm_config,a.out)

    def test_long_fid_lists_do_not_truncate_identifiers(self):
        values=['x'*72+str(n) for n in range(1000)];chunks=split_fids(values)
        self.assertGreater(len(chunks),1);self.assertTrue(all(len(c)<=32767 for c in chunks))
        self.assertEqual(','.join(chunks).split(','),values)

if __name__=='__main__':unittest.main()
