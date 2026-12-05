# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.1.x` | Yes |

## Reporting a Vulnerability

Do not open a public issue for security vulnerabilities. Report them privately through [GitHub Security Advisories](https://github.com/levimackay/kohn/security/advisories/new).

Include:

- The affected `kohn` version and platform.
- A minimal input file or command that triggers the issue (for example, a malformed log, `.fchk`, `vasprun.xml`, or compressed `.gz`/`.zst` archive causing a panic, unbounded memory growth, or out-of-bounds behavior).
- Any suggested fix if you have one.

## Threat Model Notes

`kohn` runs locally with no network I/O and is intended to parse untrusted calculation output files safely. Crashes, panics, quadratic backtracking, and archive decompression bombs on malformed inputs are treated as bugs worth fixing.
