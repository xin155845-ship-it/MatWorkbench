# Building the offline Windows distribution

Build the desktop from the public source with the PyInstaller spec in `scripts`. Build the Python wheel from the same source. The wheel and the frozen desktop must use the same version. Keep the original upstream licensing notices with every binary.

Start a new official Ubuntu 24.04 amd64 WSL image. Create a `matwork` account, install Ubuntu packages `lammps openmpi-bin python3-venv libfftw3-double3 libopenblas0-pthread`, and build the QE version pinned in `scripts/setup_qe.sh`. Package only `bin/pw.x` and `build-manifest.json` from that build into `qe-binary.tar.gz`.

Run `portable/provision-build.sh <wheel> <qe-binary.tar.gz> <runtime-constraints.txt> [wheelhouse...]` inside the clean builder as root. Run `portable/export-image.sh /mnt/d/build/runtime.tar.gz` **before** running any scientific project or initializing an AiiDA profile. The first end-user launch creates a fresh profile.

Run `python portable/assemble.py <frozen-desktop-directory> <runtime.tar.gz> <new-output-directory>` on Windows. Verify the resulting directory with `start.ps1 -CheckOnly` and complete the two-engine silicon calculation using the local API. For redistribution include the corresponding sources and notices for the exact bundled dependency versions. The public source tree and a complete runnable distribution are separate deliverables.
