# Security Policy

## Scope & Medical Safety Notice
**Nereus (NeuroMind)** is an experimental, open-source research framework for educational exploration of neurological language modeling. It is **not** a medical device, has **not** been clinically validated, and must **not** be used for diagnosis, prescriptions, treatment decisions, or medical emergencies.

## Reporting a Vulnerability
If you discover a security vulnerability (e.g., unsafe deserialization, SSRF, XML/PDF DoS, path traversal, or leaked credentials):
1. Do **not** open a public issue containing exploit details or sensitive data.
2. Report it privately via GitHub Security Advisories on [Nandhini-2006/nereus](https://github.com/Nandhini-2006/nereus/security/advisories).
3. Include minimal reproduction steps, affected file/commit, and suggested remediation if available.

## Built-In Security Controls
- **Safe serialization:** RAG BM25 (`bm25.json`) and offline embedder state (`embedder_meta.json` + `embedder_arrays.npz`) avoid `pickle` entirely.
- **Artifact integrity:** Checkpoints generate `.sha256` sidecar checksums verified automatically on load, plus `safetensors` export support.
- **Safe XML & bounded PDF parsing:** External XML feeds use `defusedxml` (blocking XXE/entity-expansion); local PDF ingestion enforces directory containment, max file size (`50 MiB`), and max page count (`200`).
- **SSRF protection:** Outbound source fetchers enforce HTTPS and an explicit NCBI/NLM host allowlist.
- **Prompt-injection & PII defenses:** Retrieved passages strip control characters and redact common injection patterns; text cleaning scrubs emails, SSNs, phone numbers, and MRN patterns.
- **CI hygiene:** Minimal GitHub Actions `permissions: contents: read`, Bandit static analysis, `pip-audit` dependency checks, and Dependabot updates.
