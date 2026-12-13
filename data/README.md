# Released data

`temporal_sbm/` contains generated event lists, group labels and generation
metadata for the five controlled networks used in the main comparison.

`prepared/main/` contains the exact compressed inputs for the five SBM networks
and MathOverflow. `prepared/extensions/` contains the exact evaluation inputs
for AskUbuntu, SuperUser and Reddit-Hyperlinks.

The `.npz` schema is:

- `node_ids`: original node identifiers;
- `source`, `target`: zero-based endpoint indices;
- `time`: event timestamps in chronological order;
- `probability`: per-event propagation probabilities;
- `rating`: retained auxiliary edge value;
- `groups`: zero-based structural or synthetic group indices.

Public-network groups are structural proxies and are not protected attributes.
See `../DATASETS.md` for provenance, processing policies and raw download links.

