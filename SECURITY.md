# Security Policy

## Reporting a vulnerability

Please report security vulnerabilities privately through GitHub's security
advisory interface for the PyEDEL repository. Do not open a public issue for a
suspected vulnerability that could expose credentials, private data, unsafe
command execution, or path traversal.

Include the affected revision, environment, reproduction steps, expected and
observed behavior, and the potential impact. Do not include real credentials or
private molecular datasets in the report.

## Scope

Security review should consider:

- subprocess invocation of docking and molecular-modeling engines;
- untrusted structure, table, XML, and archive inputs;
- filesystem paths and generated workflow scripts;
- deserialization of model and joblib artifacts;
- dependency and executable provenance;
- accidental disclosure of credentials or licensed datasets.

PyEDEL is under active development and does not yet publish a stable supported
release line. Security fixes will be assessed against the current development
branch until a versioned support policy is established.
