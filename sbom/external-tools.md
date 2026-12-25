# External docking tools

PyEDEL does not distribute these executables. They are configured and installed independently. The following entries are upstream-level license evidence, not certification of an arbitrary downloaded binary or its linked libraries.

| Tool | Upstream license evidence | Source |
| --- | --- | --- |
| AutoDock Vina | Apache-2.0 | [Official license](https://vina.scripps.edu/license/) |
| AutoDock4 | GNU GPL (official page does not specify the exact version-selection expression) | [Official AutoDock 4.2.6 download](https://autodock.scripps.edu/download-autodock4/) |
| AutoGrid | GNU GPL; the archived 4.2.6 source reports GPL version 2 or later, but binary-specific terms must be verified | [Archived AutoGrid source](https://sources.debian.org/src/autodocksuite/4.2.6-10/autogrid/setflags.cpp) |
| Vina-GPU | Apache-2.0 for the referenced upstream repository | [Vina-GPU upstream](https://github.com/DeltaGroupNJUPT/Vina-GPU) |

Separate executables do not inherit PyEDEL's MIT license. If an executable, modified build, OpenCL kernel, driver, runtime, or third-party library is redistributed, inspect the exact artifact and fulfill its applicable obligations. Record engine version, origin and executable digest in study provenance. Vina-GPU derivatives and builds are not assumed to be interchangeable.
