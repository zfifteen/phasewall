# PhaseWall Deliverable Bundle

This repository is organized as a handoff bundle for the PhaseWall CMA-ES workstream. It separates specs, patches, benchmark evidence, and vendored upstream snapshots.

## Read docs

- [docs/index.md](docs/index.md)
- [docs/spec/phasewall-tech-spec-v2.1.md](docs/spec/phasewall-tech-spec-v2.1.md)
- [docs/notes/phasewall-developer-note-v2.1.md](docs/notes/phasewall-developer-note-v2.1.md)
- [docs/playbooks/phasewall-sandbox-playbook-v2.1.md](docs/playbooks/phasewall-sandbox-playbook-v2.1.md)

## Apply patches

Patch metadata, checksums, and apply order are in [patches/manifest.yaml](patches/manifest.yaml).

- Combined patch: [patches/combined/phasewall-all.patch](patches/combined/phasewall-all.patch)
- Split patches:
  - [patches/cmaes/phasewall-cmaes.patch](patches/cmaes/phasewall-cmaes.patch)
  - [patches/optuna/phasewall-optuna.patch](patches/optuna/phasewall-optuna.patch)

## Inspect benchmark evidence

- Canonical benchmark set: `artifacts/benchmarks/canonical-2026-02-28/`
- Benchmark metadata: `artifacts/benchmarks/canonical-2026-02-28/metadata.json`
- Deliverable package: `artifacts/packages/phasewall-deliverables-2026-02-28.tar.gz`

## Repository layout

- `docs/` - technical spec, reviewer notes, and execution playbook
- `patches/` - combined and split patches with checksum manifest
- `artifacts/` - canonical benchmark outputs and packaged deliverable archive
- `vendor/upstream-snapshots/` - minimal upstream file snapshots touched by this work
- `tooling/validate_repo_layout.sh` - layout and integrity validator
