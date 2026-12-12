"""Build, archive and smoke-test the BP desktop application on its target OS."""

import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
import time
from zipfile import ZIP_DEFLATED, ZipFile

from bp_release_entry import BP_VERSION


ROOT = Path(__file__).resolve().parents[1]
APP = "DIY-AutoML-BP"
BP_ASSETS = ROOT / "src/diy_automl"


def run(command, **options):
    return subprocess.run([str(part) for part in command], check=True, **options)


def release_platform():
    machine = platform.machine().lower()
    if sys.platform == "win32" and machine in ("amd64", "x86_64"):
        return "windows-x64"
    if sys.platform == "darwin" and machine in ("arm64", "x86_64"):
        return "macos-arm64" if machine == "arm64" else "macos-x64"
    raise SystemExit(f"Unsupported BP build platform: {sys.platform} {machine}")


def copy_release_documents(bundle):
    release_documents = ROOT / "distribution/bp"
    shutil.copy2(release_documents / "README.txt", bundle / "README.txt")
    shutil.copytree(BP_ASSETS / "bp_prompts", bundle / "prompts")


def copy_notices(bundle):
    notices = bundle / "Licenses"
    notices.mkdir()
    shutil.copy2(ROOT / "LICENSE", notices / "DIY-AutoML.txt")
    for license_text in (ROOT / "distribution/bp/licenses").glob("*.txt"):
        shutil.copy2(license_text, notices / license_text.name)
    python_license = next((candidate for directory in (Path(sys.base_prefix), Path(sysconfig.get_path("stdlib")))
                           for candidate in (directory / "LICENSE.txt", directory / "LICENSE") if candidate.is_file()), None)
    if python_license is None:
        raise RuntimeError("Python installation is missing its license file")
    shutil.copy2(python_license, notices / "Python.txt")

    packages = {}
    for distribution in sorted(metadata.distributions(), key=lambda item: item.metadata["Name"].lower()):
        name = distribution.metadata["Name"]
        packages[name] = distribution.version
        for member in distribution.files or ():
            if "licenses" not in {part.lower() for part in member.parts} and not member.name.lower().startswith(
                    ("license", "licence", "copying", "notice", "authors")):
                continue
            source = distribution.locate_file(member)
            if not source.is_file() or any(part in ("..", ".") for part in member.parts):
                continue
            destination = notices / name / Path(member)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    qt = packages["PySide6_Essentials"]
    (notices / "Qt-sources.txt").write_text(
        f"This application uses the shared libraries of Qt and Qt for Python {qt} under LGPL v3.\n"
        "The libraries are stored separately from the executable, in _internal on Windows or in the .app bundle\n"
        "on macOS. The BP build scripts and application source are available in the release's source archive.\n\n"
        f"Qt source: https://download.qt.io/official_releases/qt/{qt.rsplit('.', 1)[0]}/{qt}/single/\n"
        f"Qt for Python source: https://code.qt.io/cgit/pyside/pyside-setup.git/tree/?h=v{qt}\n"
        "LGPL v3: https://www.gnu.org/licenses/lgpl-3.0.html\n"
        "GPL v3 (incorporated by LGPL v3): https://www.gnu.org/licenses/gpl-3.0.html\n",
        encoding="utf-8",
    )
    return packages


def archive_and_extract(bundle, archive, extracted):
    if sys.platform == "darwin":
        run(["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", bundle, archive])
        run(["ditto", "-x", "-k", archive, extracted])
    else:
        with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=5) as target:
            for path in sorted(bundle.rglob("*")):
                if path.is_file():
                    target.write(path, path.relative_to(bundle.parent))
        with ZipFile(archive) as target:
            target.extractall(extracted)


def build(output, work):
    target = release_platform()
    work.mkdir(parents=True, exist_ok=False)
    output.mkdir(parents=True, exist_ok=True)
    dist, build_directory = work / "frozen", work / "build"
    icon = BP_ASSETS / "bp_icon.jpg"
    started = time.perf_counter()
    run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--onedir", "--windowed", "--noupx",
         "--name", APP, "--distpath", dist, "--workpath", build_directory, "--specpath", work,
         "--osx-bundle-identifier", "io.github.okamasaya.diyautoml.bp", "--paths", ROOT / "src",
         "--icon", icon, "--add-data", f"{icon}:diy_automl",
         "--add-data", f"{BP_ASSETS / 'bp_prompts'}:diy_automl/bp_prompts",
         "--add-data", f"{BP_ASSETS / 'bp_locale_en.json'}:diy_automl",
         ROOT / "scripts/bp_release_entry.py"], cwd=work)
    stamp = f"{APP}-{BP_VERSION}-{target}"
    archive = output / (stamp + ".zip")
    if archive.exists():
        raise FileExistsError(archive)
    stage = work / "stage"
    stage.mkdir()
    bundle = stage / APP
    if target.startswith("macos-"):
        bundle.mkdir()
        (dist / f"{APP}.app").rename(bundle / f"{APP}.app")
    else:
        (dist / APP).rename(bundle)
    copy_release_documents(bundle)
    packages = copy_notices(bundle)
    metadata_path = bundle / "build-info.json"
    revision = os.environ.get("GITHUB_SHA") or run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                                 capture_output=True).stdout.strip()
    if not os.environ.get("GITHUB_SHA"):
        status = run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                     text=True, capture_output=True).stdout
        if status.strip():
            revision += "-dirty"
    info = {"app_version": BP_VERSION, "source_commit": revision, "target": target,
            "python": platform.python_version(), "dependencies": packages}
    metadata_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    temporary_zip = work / archive.name
    archive_and_extract(bundle, temporary_zip, work / "extracted")
    unpacked = work / "extracted" / APP
    if target.startswith("macos-"):
        app = unpacked / f"{APP}.app"
        run(["codesign", "--verify", "--deep", "--strict", app])
        program = app / "Contents" / "MacOS" / APP
    else:
        program = unpacked / f"{APP}.exe"
    smoke = work / "smoke"
    smoke.mkdir()
    environment = {key: value for key, value in os.environ.items() if key not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    if (ROOT / "src/diy_automl/_bp_build_profile.py").is_file():
        environment["BP_VERIFY_PROFILE"] = "1"
    try:
        run([program, "--self-test", smoke], cwd=smoke, env=environment, timeout=550)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        diagnostic = smoke / "error.txt"
        raise RuntimeError(diagnostic.read_text(encoding="utf-8") if diagnostic.exists() else str(error)) from error
    evidence = json.loads((smoke / "smoke.json").read_text(encoding="utf-8"))
    if evidence["version"] != BP_VERSION:
        raise RuntimeError("The unpacked application version does not match the archive name")
    with temporary_zip.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    info.update(sha256=digest, size_bytes=temporary_zip.stat().st_size, smoke=evidence,
                build_and_test_seconds=round(time.perf_counter() - started, 1))
    shutil.move(temporary_zip, archive)
    (output / (stamp + ".json")).write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{archive}\n{digest}  {archive.name}\n{json.dumps(evidence, ensure_ascii=False)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist/bp")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "runs/bp-package")
    parser.add_argument("--print-version", action="store_true")
    args = parser.parse_args()
    if args.print_version:
        print(BP_VERSION)
    else:
        build(args.output.resolve(), args.work_dir.resolve())


if __name__ == "__main__":
    main()
