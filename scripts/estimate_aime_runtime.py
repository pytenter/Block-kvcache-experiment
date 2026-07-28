import argparse,json,statistics
from pathlib import Path
def main():
 p=argparse.ArgumentParser();p.add_argument('files',nargs='+');p.add_argument('--out',required=True);a=p.parse_args(); rows=[]
 for f in a.files: rows += [json.loads(x) for x in Path(f).read_text().splitlines()]
 by={r['method']:r for r in rows}; total=sum(r['runtime_seconds'] for r in rows); lines=['# AIME Runtime Estimate','']
 for m,r in by.items(): lines.append(f"- {m}: {r['runtime_seconds']:.1f}s, {r['generated_tokens']} generated tokens")
 for n in (5,8,15): lines.append(f"- Estimated {n} problems: {n*total:.1f}s")
 Path(a.out).write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
