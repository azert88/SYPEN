# energymind-contracts

Contrats d'entrée/sortie de la couche agentique d'EnergyMind (TSYP14), v1.0.0.

> was `energymind-agent-contracts/` until 2026-11-20 (the package name `energymind_contracts` is unchanged).

- `energymind_contracts/` — modèles Pydantic v2, hash canonique, validation croisée.
- `schemas/` — JSON Schemas (pour valider sans Python).
- `examples/` — scénario complet de l'incident I17 (maison H12).

```bash
pip install -e ".[dev]"
pytest tests -q
python scripts/build_examples.py && python scripts/export_schemas.py   # régénérer après une modification
```
