import hashlib, json, subprocess, sys
from pathlib import Path

def digest(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()

def inventory(root):
    return {p.name: [str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(Path(root).iterdir()) if p.is_file()}

if sys.argv[1] == 'write':
    _, _, run, train, test, meta, evalmeta, ref, cat, filt, seed, jobs, project, traindir, testdir = sys.argv
    run = Path(run)
    cfg = json.loads((run/'effective_config.json').read_text())
    code = {str(p.relative_to(project)): digest(p) for p in sorted((Path(project)/'network_parser').rglob('*.py'))}
    if not code: raise SystemExit('No NetworkParser Python source found')
    manifest = dict(inputs={k:digest(v) for k,v in [('train_manifest',train),('test_manifest',test),('train_metadata',meta),('test_metadata',evalmeta),('reference',ref)]}, config=cfg, filter=filt, random_state=seed, n_jobs=jobs, code=code, train_inventory=inventory(traindir), test_inventory=inventory(testdir))
    if cfg.get('seed_known_markers'): manifest['catalogue']=digest(cfg['known_markers_path'])
    (run/'comparison_provenance.json').write_text(json.dumps(manifest,sort_keys=True,indent=2))
else:
    a,b = [json.loads((Path(p).parent/'comparison_provenance.json').read_text()) for p in sys.argv[2:]]
    mismatch = sorted(k for k in a.keys() | b.keys() if a.get(k)!=b.get(k))
    if mismatch: raise SystemExit('Unmatched provenance: '+', '.join(mismatch))
    print('Matched comparison provenance verified')
