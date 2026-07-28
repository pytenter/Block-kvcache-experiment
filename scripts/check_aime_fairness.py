import argparse, json
from pathlib import Path

def load(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]
def main():
    p=argparse.ArgumentParser(); p.add_argument('--fp16',required=True); p.add_argument('--channel',required=True); p.add_argument('--block',required=True); p.add_argument('--out',required=True); a=p.parse_args()
    runs={k:load(v) for k,v in {'fp16':a.fp16,'channel':a.channel,'block':a.block}.items()}; issues=[]
    ids=[set(x['sample_id'] for x in rows) for rows in runs.values()]
    if not (ids[0]==ids[1]==ids[2]): issues.append('sample_id sets differ')
    for sid in set.intersection(*ids):
        rows=[next(x for x in r if x['sample_id']==sid) for r in runs.values()]
        for f in ('prompt_sha256','reference_answer','generation_seed','generation_config_hash','max_new_tokens'):
            if len({str(x[f]) for x in rows})!=1: issues.append(f'{sid}: {f} differs')
    metas={k:json.loads(Path(v).with_suffix('.meta.json').read_text()) for k,v in {'fp16':a.fp16,'channel':a.channel,'block':a.block}.items()}
    for q in ('channel','block'):
        m=metas[q]
        if m.get('K_target_bit_budget')!=3.0 or m.get('V_bit_width')!=2 or m.get('cache_patch_runtime_stats',{}).get('flush_calls',0)<=0: issues.append(f'{q}: quantization contract failed')
    cm,bm=metas['channel'],metas['block']
    for name, meta in metas.items():
        generation = meta.get('generation_config', {})
        expected = {'temperature': 0.6, 'top_p': 0.95, 'max_new_tokens': 32768, 'batch_size': 1, 'num_responses': 1}
        for field, value in expected.items():
            if generation.get(field) != value:
                issues.append(f'{name}: generation_config.{field} is not {value}')
    for c,b in zip(cm.get('key_per_layer_head_allocation',[]),bm.get('key_per_layer_head_allocation',[])):
        if c['expanded_channel_histogram']!=b['expanded_channel_histogram']: issues.append(f"L{c['layer']}H{c['kv_head']}: hist differs")
        if b['allocation_unit']!='rope_block' or b['allocation_shape']!=[64]: issues.append('block RoPE layout invalid')
    Path(a.out).write_text(json.dumps({'passed':not issues,'issues':issues},indent=2)+'\n'); print(json.dumps({'passed':not issues,'issues':issues}))
    if issues: raise SystemExit(1)
if __name__=='__main__': main()
