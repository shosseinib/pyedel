"use strict";

const versionPanel = document.querySelector("[data-pyedel-release]");
if (versionPanel) {
  const release = versionPanel.dataset.pyedelRelease;
  const docsRoot = new URL(".", new URL(versionPanel.dataset.docRoot, document.baseURI));
  const archiveSuffix = `/versions/${release}/`;
  const archived = docsRoot.pathname.endsWith(archiveSuffix);
  const siteRoot = archived ? new URL("../../", docsRoot) : docsRoot;

  fetch(new URL("versions.json", siteRoot))
    .then((response) => {
      if (!response.ok) throw new Error("Version catalog unavailable");
      return response.json();
    })
    .then(({ stable, versions }) => {
      if (!Array.isArray(versions) || !versions.includes(stable) ||
          !versions.includes(release) || !versions.every((v) =>
            typeof v === "string" && /^\d+\.\d+\.\d+$/.test(v))) return;

      const links = [
        ["Stable (" + stable + ")", "", !archived],
        ...versions.map((v) => [v, `versions/${v}/`, archived && release === v]),
      ];
      const details = versionPanel.querySelector("details");
      const list = details.querySelector("ul");
      for (const [label, path, active] of links) {
        const item = document.createElement("li");
        const link = document.createElement("a");
        link.href = new URL(path, siteRoot).href;
        link.textContent = label;
        if (active) link.setAttribute("aria-current", "true");
        item.append(link);
        list.append(item);
      }
      details.hidden = false;
    })
    .catch(() => {
      // A standalone Sphinx build still shows the installed release.
    });
}
