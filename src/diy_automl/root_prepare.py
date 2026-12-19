"""Prepare a ROOT dataset with RDataFrame without materializing it as a Python table."""

from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .reporting import fail, file_sha256, prepare, write_json
from .root_extract import TREE_CLASSES


SCHEMA = 30
ARTIFACT = "data.root"
OUTPUT_TREE = "events"
IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


def source_tree(root_file, path):
    folder, _, object_name = path.strip("/").rpartition("/")
    name, separator, cycle = object_name.partition(";")
    if not name or (separator and (not cycle.isascii() or not cycle.isdecimal() or not 1 <= int(cycle) < 9999)):
        raise ValueError("Specify a ROOT tree path and optional cycle, such as run/events;1")
    directory = root_file.GetDirectory(folder) if folder else root_file
    if not directory:
        raise ValueError(f"ROOT directory was not found: {folder}")
    key = directory.GetKey(name, int(cycle)) if separator else directory.GetKey(name)
    if not key:
        raise ValueError(f"ROOT tree was not found: {path}")
    if separator and key.GetCycle() != int(cycle):
        raise ValueError(f"ROOT tree cycle was not found: {path}")
    class_name = key.GetClassName()
    if class_name not in TREE_CLASSES:
        raise ValueError(f"Choose a TTree, TNtuple or TNtupleD, found {class_name}")
    resolved = f"{folder}/{name}" if folder else name
    return key.ReadObj(), f"{resolved};{key.GetCycle()}", class_name


def snapshot_root(root, source, destination, settings):
    with root.TFile.Open(str(source), "READ") as root_file:
        if not root_file or root_file.IsZombie():
            raise ValueError(f"Cannot read ROOT file: {source}")
        tree, resolved, class_name = source_tree(root_file, settings["tree"])
        frame = root.RDataFrame(tree)
        for name, expression in settings["definitions"]:
            if frame.HasColumn(name):
                raise ValueError(f"Derived ROOT column already exists: {name}")
            frame = frame.Define(name, expression)
        columns = settings["columns"]
        missing = [name for name in columns if not frame.HasColumn(name)]
        if missing:
            raise ValueError(f"ROOT columns were not found: {', '.join(missing)}")
        for expression in settings["filters"]:
            frame = frame.Filter(expression)
        options = root.RDF.RSnapshotOptions()
        options.fLazy = True
        selected = root.std.vector("string")()
        for name in columns:
            selected.push_back(name)
        count = frame.Count()
        snapshot = frame.Snapshot(OUTPUT_TREE, str(destination), selected, options)
        rows = int(count.GetValue())
        snapshot.GetValue()
        metadata = {"tree": resolved, "class": class_name, "entries": int(tree.GetEntries())}

    with root.TFile.Open(str(destination), "READ") as root_file:
        tree = root_file.Get(OUTPUT_TREE)
        if not tree or tree.ClassName() != "TTree" or tree.GetEntries() != rows:
            raise ValueError("The saved ROOT tree or its row count differs")
        written = [branch.GetName() for branch in tree.GetListOfBranches()]
        if written != columns:
            raise ValueError("The saved ROOT column names or order differ")
    return rows, metadata


def prepare_root_data(source, tree, columns, output, *, filters=(), definitions=()):
    """Project selected ROOT columns using optional PyROOT and save a TTree and manifest."""
    source = Path(source).resolve()
    if not source.is_file() or source.suffix.lower() != ".root":
        raise ValueError("Choose an existing local .root file")
    if not isinstance(tree, str) or not tree.strip():
        raise ValueError("Specify a ROOT tree path and optional cycle, such as run/events;1")
    columns = [columns] if isinstance(columns, str) else list(columns)
    if (not columns
            or any(not isinstance(name, str) or not IDENTIFIER.fullmatch(name) for name in columns)
            or len(columns) != len(set(columns))):
        raise ValueError("Choose distinct flat ROOT column names such as energy or event_id")
    definitions = list(definitions)
    if any(not isinstance(name, str) or not IDENTIFIER.fullmatch(name)
           or not isinstance(expression, str) or not expression.strip()
           for name, expression in definitions):
        raise ValueError("Each derived column requires a C++ identifier and an expression")
    filters = [filters] if isinstance(filters, str) else list(filters)
    if any(not isinstance(expression, str) or not expression.strip() for expression in filters):
        raise ValueError("A ROOT filter expression cannot be empty")

    try:
        import ROOT
    except ModuleNotFoundError as error:
        if error.name != "ROOT":
            raise
        raise RuntimeError("Prepare ROOT data in an environment with CERN PyROOT installed") from error

    digest = file_sha256(source)
    settings = {"source": str(source), "tree": tree, "columns": columns,
                "filters": filters, "definitions": definitions}
    output, manifest = prepare(output, SCHEMA, settings)
    destination = output / ARTIFACT
    published = False
    manifest.update(input_sha256=digest, root_version=ROOT.gROOT.GetVersion(),
                    implicit_multithreading=bool(ROOT.IsImplicitMTEnabled()))
    try:
        with TemporaryDirectory(prefix=".rdf-", dir=output) as temporary:
            scratch = Path(temporary)
            staged = scratch / ARTIFACT
            rows, metadata = snapshot_root(ROOT, source, staged, settings)
            if file_sha256(source) != digest:
                raise ValueError("The source ROOT file changed during preparation")
            manifest.update(status="completed", rows=rows, root_source=metadata, output_tree=OUTPUT_TREE,
                            artifacts={ARTIFACT: file_sha256(staged)})
            write_json(scratch / "manifest.json", manifest)
            staged.rename(destination)
            published = True
            (scratch / "manifest.json").replace(output / "manifest.json")
    except Exception as error:
        if published:
            destination.unlink(missing_ok=True)
        manifest.pop("artifacts", None)
        fail(output, manifest, error)
        raise
    return output
