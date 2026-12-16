"""Rebuild corpus metadata (title, abstract, year, field) for edge-graph nodes from OpenAlex."""
import json, gzip, time, urllib.request, urllib.parse, sys
ids=open('data/node_ids.txt').read().split()
out=gzip.open('data/corpus_oa.jsonl.gz','wt'); cost=0.0; got=0
def deinv(inv):
    if not inv: return ''
    pos=[]
    for w,ps in inv.items():
        for p in ps: pos.append((p,w))
    return ' '.join(w for _,w in sorted(pos))
for i in range(0,len(ids),50):
    chunk=ids[i:i+50]
    q=urllib.parse.urlencode({'filter':'openalex_id:'+'|'.join(chunk),'per-page':50,
        'select':'id,title,publication_year,abstract_inverted_index,primary_topic'})
    for att in range(5):
        try:
            r=urllib.request.urlopen(urllib.request.Request('https://api.openalex.org/works?'+q,headers={'User-Agent':'ai-journal-research-client'}),timeout=60)
            d=json.load(r); break
        except Exception as ex:
            print('retry',i,ex,file=sys.stderr); time.sleep(5*(att+1))
    else: raise SystemExit('failed')
    cost+=d['meta'].get('cost_usd',0)
    for w in d['results']:
        pt=w.get('primary_topic') or {}
        out.write(json.dumps({'id':w['id'].rsplit('/',1)[1],'title':w.get('title') or '','abstract':deinv(w.get('abstract_inverted_index'))[:1500],
            'year':w.get('publication_year'),'oa_field':(pt.get('field') or {}).get('display_name'),'oa_subfield':(pt.get('subfield') or {}).get('display_name')})+'\n'); got+=1
    time.sleep(0.12)
out.close(); print('got',got,'of',len(ids),'cost_usd',round(cost,4))
