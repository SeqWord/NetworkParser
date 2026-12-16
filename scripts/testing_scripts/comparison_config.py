import json, sys
from pathlib import Path
base, output, seed, catalogue, random_state = sys.argv[1:]
cfg = json.loads(Path(base).read_text())
cfg.update(random_state=int(random_state), seed_known_markers=seed in ("1", "true"))
if cfg["seed_known_markers"]:
    cfg.update(known_markers_path=str(Path(catalogue).resolve()), seed_known_markers_mode="force_include", seed_known_markers_stage_substrings="amr,resistance,pheno,profile,resistant,susceptible", seed_known_markers_max=None)
Path(output).write_text(json.dumps(cfg, indent=2) + "\n")
