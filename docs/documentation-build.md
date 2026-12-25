# Building the documentation

PyEDEL uses NumPy-style docstrings and type annotations as the source for API
contracts. Sphinx Autodoc and Napoleon render them with the standard Furo
theme. MyST renders Markdown guides alongside reStructuredText API pages.

The documentation separates tutorials, task guidance, reference, and scientific
explanation. The reference distinguishes researcher operations and extension
contracts. Public names are those intentionally exported through the seven
scientific subpackages; documentation does not promote private implementation
modules to public interfaces.

Use CPython 3.14 and install the matching distribution with the preparation,
cheminformatics, and boosting extras in an isolated documentation environment.
The docs environment needs optional Python modules because Autodoc imports
real objects. External docking binaries and biological datasets are unnecessary
for building these pages. Do not mock missing scientific dependencies to
obtain a successful reference build.

From the repository root, with that environment active:

```bash
python -m pip install -r docs/requirements.txt
python -m sphinx -W -b html docs /path/to/local-html-output
```

The three direct documentation tools are pinned separately from runtime
requirements. Record resolved versions for reproducibility. The Read the Docs
configuration uses Python 3.14 and the same requirements file. Check hosted
builds independently of local builds.

Document public scientific contracts in their defining source, not a second
hand-written list of signatures. Add units, identity, invariants, failure
semantics and provenance limits where they are relevant. Keep summaries concise and avoid unverified claims. When an
export changes, review its reference entry and validate the resulting inventory.
Mermaid blocks appear as source text in the HTML build and as diagrams on
GitHub.

## Versioned public site

Keep the existing Cloudflare Pages project and documentation URL,
https://pyedel.pages.dev/. Use the reviewed public source export as the build
input and preserve the existing deployment access policy. The Read the Docs
configuration can still build standalone previews.
A preview shows its installed version and needs no shared version catalog.

Build each release once from its reviewed public source export and matching
installed distribution. Use the warning-as-error Sphinx command above. Store
the output under a permanent directory named for that release, such as
archive/0.3.0. Keep prior accepted directories as immutable build artifacts.
The assembler reads those directories and creates a fresh deployment tree:

```bash
poetry run python docs/assemble_site.py archive 0.3.0 public-html
```

Use public-html as the static output directory of the existing Cloudflare Pages
project. The root serves the stable HTML directly,
including subpages and search. Each release also has a permanent address such
as versions/0.3.0/. The selector in the Furo sidebar reads the shared catalog
and opens the selected version's homepage. It works under a site prefix.
A missing catalog leaves the installed version label visible. To promote
a new release, add its build to the retained archive and pass its version as
the stable argument. Assembly copies existing unmodified release HTML into the
new deployment tree. Existing releases need no Sphinx rebuild. Keep the
version catalog uncached or use a short cache lifetime.

The public deployment inputs are the reviewed public source tree and previous
public HTML builds. Do not fetch the private development repository or its
fixtures for documentation deployment. No deployment configuration has to be
activated before the owner authorizes publication.
