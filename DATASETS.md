# Dataset provenance and release policy

## Files included in the repository

The repository includes five generated temporal stochastic block models under
`data/temporal_sbm/`. It also includes the exact compressed NumPy inputs used by
the reported experiments under `data/prepared/`:

- five controlled SBM networks;
- full MathOverflow temporal interaction data after deterministic preprocessing;
- AskUbuntu, SuperUser and Reddit-Hyperlinks evaluation splits.

These processed files make metric and algorithm reruns independent of changes
to upstream download servers. Their hashes are recorded in
`data/MANIFEST.sha256` and `data/MANIFEST.json`.

## Raw files downloaded from SNAP

Raw third-party files are not redistributed. `scripts/download_data.py`
downloads them from the official Stanford Network Analysis Project endpoints
and verifies the expected SHA-256 digest.

| Key | Raw file | Official source | Expected SHA-256 |
|---|---|---|---|
| `mathoverflow` | `sx-mathoverflow.txt.gz` | <https://snap.stanford.edu/data/sx-mathoverflow.html> | `cdc635fda76dab06ab02ca242563fa333bb83d096571342ef0326d85ff0c04da` |
| `askubuntu` | `sx-askubuntu.txt.gz` | <https://snap.stanford.edu/data/sx-stackoverflow.html> | `54af4be03bf77030e8894e445679c4e20614f0b82d68fc8cb49431f70e07a0f6` |
| `superuser` | `sx-superuser.txt.gz` | <https://snap.stanford.edu/data/sx-stackoverflow.html> | `35367fa1357d28ba92b06f75a2616cdf983e0c5b70b9560f36440e39648cc928` |
| `reddit` | `soc-redditHyperlinks-body.tsv` | <https://snap.stanford.edu/data/soc-RedditHyperlinks.html> | `9bbf57511dc0da7369c2e896d865b68f170136def4f223f4c9e9e10818f4bfb5` |
| `wikitalk` | `wiki-talk-temporal.txt.gz` | <https://snap.stanford.edu/data/wiki-talk-temporal.html> | `2053b1f5bb3c46320f8e4da91aa6d7d79ec8d78e2c8cc99cede609c0c375f33e` |
| `stackoverflow-a2q` | `sx-stackoverflow-a2q.txt.gz` | <https://snap.stanford.edu/data/sx-stackoverflow.html> | Recorded in `preparation_report.json` after the size-checked download |

## Processing policies

- **MathOverflow:** all 24,759 nodes and 390,441 non-self directed temporal
  events are retained. Six largest Louvain communities are kept separately and
  all remaining communities are merged into `Other`.
- **Communication extensions:** the earliest 20% of events determines active
  nodes and structural communities. The remaining 80% is used for diffusion
  evaluation. Direction is preserved.
- **WikiTalk scalability:** nested 10K, 100K and 1M activity-ranked node sets are
  constructed with deterministic event sampling and eight balanced activity
  strata. These strata are scalability proxies only.
- **StackOverflow-A2Q scalability:** nested 100K, 1M and 2M activity-ranked node
  sets are constructed with the same deterministic event-sampling rule. The
  focused runner evaluates MO-MSA-v3 only and is evidence of computational
  feasibility, not an equal-budget algorithm comparison.
- **Controlled SBM:** generation parameters and random seeds are stored beside
  each event list in JSON metadata.

Users remain responsible for complying with the upstream dataset terms.

