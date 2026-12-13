from pathlib import Path
import csv, json, math, random

OUT = Path(__file__).resolve().parent.parent / 'data' / 'temporal_sbm'
CONFIGS = [
    ('sbm_6groups_moderate_imbalance', [420, 180, 120, 80, 50, 30]),
    ('sbm_6groups_extreme_imbalance', [700, 140, 35, 15, 8, 2]),
]

for name, sizes in CONFIGS:
    rng = random.Random(20261202 + sum(map(ord, name)))
    groups = []
    for g, size in enumerate(sizes):
        groups.extend([g] * size)
    nodes = list(range(len(groups)))
    events = []
    steps = 30
    for t in range(steps):
        temporal = 0.7 + 0.6 * (0.5 + 0.5 * math.sin(2 * math.pi * t / steps))
        for u in nodes:
            for _ in range(8):
                v = rng.choice(nodes)
                if u == v:
                    continue
                prob = (0.08 if groups[u] == groups[v] else 0.01) * temporal
                if rng.random() < prob:
                    events.append((u, v, t))
    with (OUT / f'{name}.txt').open('w', encoding='utf-8') as f:
        f.writelines(f'{u} {v} {t}\n' for u, v, t in events)
    with (OUT / f'{name}_groups.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['node', 'group']); w.writerows((u, g) for u, g in enumerate(groups))
    (OUT / f'{name}_metadata.json').write_text(json.dumps({'name': name, 'sizes': sizes, 'events': len(events), 'time_steps': steps, 'seed': 20261202 + sum(map(ord, name))}, indent=2), encoding='utf-8')
    print(name, len(nodes), len(events), sizes)
