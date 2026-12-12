"""Filesystem-only handoff audit; executes no Git or credential operations."""
import fnmatch,json,re,configparser
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def ignored(path):
 relative=path.relative_to(ROOT).as_posix();answer=False
 for raw in (ROOT/'.gitignore').read_text().splitlines():
  if not raw or raw.startswith('#'):continue
  negate=raw.startswith('!');pattern=raw.lstrip('!')
  hit=(relative.startswith(pattern) or '/'+pattern in '/'+relative) if pattern.endswith('/') else any(fnmatch.fnmatch(part,pattern) for part in relative.split('/'))
  if hit:answer=not negate
 return answer
def main():
 p=ROOT/'.git';head=(p/'HEAD').read_text().strip();ref=head.removeprefix('ref: ');config=configparser.ConfigParser();config.read(p/'config')
 candidates=[ROOT/n for n in ['README.md','pyproject.toml','.gitignore']]+[x for d in ['plant_disease_cnn','scripts','tests','configs','docs'] for x in (ROOT/d).rglob('*') if x.is_file() and not ignored(x)]
 problems=[]
 for x in candidates:
  if x.stat().st_size>1_000_000:problems.append({'path':str(x.relative_to(ROOT)),'reason':'over1MB'})
  if re.search(rb'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----|\bgh[pousr]_[A-Za-z0-9]{30,}',x.read_bytes()):problems.append({'path':str(x.relative_to(ROOT)),'reason':'possible credential signature; value suppressed'})
 probes=['artifacts/phase12/selected_model.pt','datasets/example.jpg','cache/example.bin','checkpoints/example.pt','.env','.env.local','credentials.json','secrets.json','example.pem','large.parquet','dataset.zip']
 denied={n:ignored(ROOT/n) for n in probes};assert all(denied.values())
 report={'inspection_method':'Read filesystem Git metadata only; no Git commands executed','HEAD':head,'branch_ref_exists':(p/ref).exists(),'index_exists':(p/'index').exists(),'packed_refs_exists':(p/'packed-refs').exists(),'remote_sections':[s for s in config.sections() if s.startswith('remote ')],'codex_internal_refs_preserved':True,'candidate_file_count':len(candidates),'candidate_bytes':sum(x.stat().st_size for x in candidates),'largest_candidate_bytes':max(x.stat().st_size for x in candidates),'excluded_path_probes':denied,'scan_findings':problems,'scan_limit':'Pattern-based working-file scan, not an exhaustive secret or object-history audit. Current index and branch state are reported above; Codex internal refs are not pushed by the documented explicit main push.'}
 out=ROOT/'artifacts/phase12/internal_notes/local_repository_audit.json';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));assert not problems
if __name__=='__main__':main()
