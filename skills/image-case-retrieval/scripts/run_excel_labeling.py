"""Label questions from Excel; preserve source rows and append ranked fid lists.

Inference receives only case ID and query text. Existing label/answer columns
are preserved in the exported copy and are never sent to the search pipeline.
"""
import argparse,csv,hashlib,json,os
from pathlib import Path
from types import SimpleNamespace
import openpyxl
import pipeline as p
from budgeted_review import seal_write
from boundary_review import read_parent
from evidence_search import run as search
from initialize_evidence import initialize
from score_weighted import file_ids
from weighted_retrieval import sha

def read_cases(file):
    book=openpyxl.load_workbook(file,read_only=True,data_only=True)
    try:
        sheet=book.worksheets[0]; rows=iter(sheet.values)
        heads=[str(v or '').strip() for v in next(rows)]
        def column(aliases):
            hits=[n for n,h in enumerate(heads) if h in aliases]
            if len(hits)!=1:raise ValueError('Require exactly one column from: '+','.join(aliases))
            return hits[0]
        ic=column(['用例编号']); qc=column(['原始Query','原始 Query','原始输入'])
        result=[];seen=set()
        for n,row in enumerate(rows,2):
            ident=row[ic] if ic<len(row) else None;query=row[qc] if qc<len(row) else None
            if ident in (None,'') and query in (None,''):continue
            ident=str(ident if ident is not None else '').strip();query=str(query if query is not None else '').strip()
            if not ident or not query or ident in seen:raise ValueError(f'Empty or duplicate case ID/query at Excel row {n}')
            seen.add(ident);result.append(dict(row=n,id=ident,query=query))
        if not result:raise ValueError('No nonempty cases')
        return result
    finally:book.close()

def split_fids(values):
    chunks=['']
    for value in values:
        if len(value)>32767:raise ValueError('One image identifier exceeds Excel cell capacity')
        if chunks[-1] and len(chunks[-1])+1+len(value)>32767:chunks.append(value)
        else:chunks[-1]+=(',' if chunks[-1] else '')+value
    return chunks

def export(input_file,cases,states,out):
    book=openpyxl.load_workbook(input_file);sheet=book.worksheets[0]
    width=max((len(split_fids(states.get(c['id'],{}).get('fids',[]))) for c in cases),default=1)
    start=sheet.max_column+1
    headers=['fid返回列表']+[f'fid返回列表（续{n}）' for n in range(1,width)]+['处理状态','返回图片数','无fid图片数','异常类型']
    for n,h in enumerate(headers,start):sheet.cell(1,n,h)
    for c in cases:
        s=states.get(c['id'],{});chunks=split_fids(s.get('fids',[]))
        vals=chunks+['']*(width-len(chunks))+[s.get('status','待处理'),s.get('count'),s.get('unmapped'),s.get('error','')]
        for n,v in enumerate(vals,start):sheet.cell(c['row'],n,v)
    for n in range(start,start+len(headers)):sheet.column_dimensions[openpyxl.utils.get_column_letter(n)].width=32 if n<start+width else 18
    target=out/'标注结果.xlsx';temp=out/'标注结果.tmp.xlsx';book.save(temp);book.close();os.replace(temp,target)
    return target

def run(a,search_runner=search):
    cases=read_cases(a.input);a.out.mkdir(parents=True,exist_ok=True)
    batch_size=getattr(a,'batch_size',8)
    if not 1<=batch_size<=64:raise ValueError('Excel query batch size must be 1..64')
    model=a.model or Path(__file__).resolve().parents[1]/'assets/semantic-ranker'
    policy,recipe=initialize(a.llm_config,a.vlm_config,a.out/'runtime',model)
    seal_write(a.out/'excel_job.json',dict(input_sha256=sha(a.input),cases=cases,recipe=sha(recipe),
        gallery_inventory=sha(a.gallery/'inventory.json'),code=sha(Path(__file__)),batch_size=batch_size))
    if (a.out/'completion.json').exists():
        from budgeted_review import sealed
        completion=sealed(a.out/'completion.json')
        for field,name in [('job','excel_job.json'),('results','标注结果.xlsx'),('relations','返回关系明细.csv'),('status','status.json')]:
            if completion[field]!=sha(a.out/name):raise ValueError('Completed Excel job changed')
        return a.out/'标注结果.xlsx'
    states={}; target=a.out/'status.json'
    if target.exists():states=p.read_json(target)
    inv=p.read_json(a.gallery/'inventory.json');mapping=file_ids(a.data_root,inv)
    aliases={}
    for fid,image in sorted(mapping.items()):aliases.setdefault(image,fid)
    paths={r['id']:r['path'] for r in inv['images']}
    for case in cases:
        q=case['id']
        if states.get(q,{}).get('status')=='已完成':
            previous,_,_=read_parent(a.out/states[q]['result_directory'])
            if previous['ranker'][q]!=states[q]['image_ids']:raise ValueError('Completed result changed')
    for start in range(0,len(cases),batch_size):
        group=[c for c in cases[start:start+batch_size] if states.get(c['id'],{}).get('status')!='已完成']
        if not group:continue
        identity=json.dumps([[c['id'],c['query']] for c in group],ensure_ascii=False)
        folder=a.out/'batches'/hashlib.sha256(identity.encode()).hexdigest()[:24]
        folder.mkdir(parents=True,exist_ok=True);queries=folder/'queries.json'
        seal_write(queries,{c['id']:c['query'] for c in group})
        args=SimpleNamespace(gallery=a.gallery,queries=queries,out=folder,model=model,policy=policy,recipe=recipe,
            text_config=a.llm_config,vision_config=a.vlm_config,photo_root=a.data_root,
            plans=None,contrast=None,key_file=None,text_model=a.text_model,text_index=a.text_index,
            clip_model=a.clip_model,clip_index=a.clip_index,vision_gallery=None,media_receipt=None,
            vlm_workers=a.vlm_workers,allow_gallery_update=a.allow_gallery_update)
        try:
            result=search_runner(args);data,_,_=read_parent(result)
            for case in group:
                q=case['id'];items=data['ranker'][q]
                states[q]=dict(status='已完成',image_ids=items,count=len(items),unmapped=sum(i not in aliases for i in items),
                    fids=[aliases.get(i,'[无fid]'+paths[i]) for i in items],result_directory=str(result.relative_to(a.out)))
        except Exception as exc:
            for case in group:states[case['id']]=dict(status='失败',error=type(exc).__name__)
            p.write_json(target,states);export(a.input,cases,states,a.out)
            raise
        p.write_json(target,states);export(a.input,cases,states,a.out)
    with (a.out/'返回关系明细.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['用例编号','原始Query','排名','fid','内部图片编号','相对路径'])
        for case in cases:
            for rank,i in enumerate(states[case['id']]['image_ids'],1):writer.writerow([case['id'],case['query'],rank,aliases.get(i,''),i,paths[i]])
    seal_write(a.out/'completion.json',dict(input=sha(a.input),job=sha(a.out/'excel_job.json'),
        results=sha(a.out/'标注结果.xlsx'),relations=sha(a.out/'返回关系明细.csv'),status=sha(target)))
    return a.out/'标注结果.xlsx'

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('input','data-root','gallery','llm-config','vlm-config','text-model','clip-model','out'):
        p.add_argument('--'+name,type=Path,required=True)
    for name in ('model','text-index','clip-index'):p.add_argument('--'+name,type=Path)
    p.add_argument('--vlm-workers',type=int,choices=(1,2),default=2)
    p.add_argument('--batch-size',type=int,default=8,help='Questions per batch; permits shared-image VLM grouping and batch-level resume')
    p.add_argument('--allow-gallery-update',action='store_true')
    print(run(p.parse_args()))
