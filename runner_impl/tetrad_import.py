"""Resolve imports of pinned Tetrad classes directly with JPype's JClass.

Register in a fresh Tetrad fit process before the stock adapter starts the JVM.
The Windows JPype package importer can fail to enumerate a JAR through zipfs.
Its class loader still resolves the same classes by their binary names.
"""
import hashlib
import importlib.util
from pathlib import Path
import sys
import types
from zipfile import ZipFile

PIN = "0ed834a888dabdd4735b107c646d3c8c7cc7a6dcd4691aacd30bcc2c6affac8d"


def register():
    import jpype

    # copy.py can probe this optional Jython class while importing pure Python dependencies.
    # CPython has no Jython bridge; let that probe raise the standard ModuleNotFoundError.
    sys.modules.setdefault("org.python.core", None)
    spec = importlib.util.find_spec("pytetrad")
    jars = list(Path(next(iter(spec.submodule_search_locations))).glob("resources/*.jar"))
    if len(jars) != 1 or hashlib.sha256(jars[0].read_bytes()).hexdigest() != PIN:
        raise ValueError("Expected the pinned Tetrad JAR before setting up Windows Java imports.")
    if "edu" in sys.modules or jpype.isJVMStarted():
        raise RuntimeError("The Tetrad import bridge requires a fresh worker.")
    with ZipFile(jars[0]) as jar:
        classes = {name[:-6].replace("/", ".") for name in jar.namelist()
                   if name.startswith("edu/cmu/tetrad/") and name.endswith(".class") and "$" not in name}

    def expose():
        packages = set()
        for name in classes:
            package = name.rpartition(".")[0]
            while package and package not in packages:
                packages.add(package)
                package = package.rpartition(".")[0]
        for name in sorted(packages, key=lambda x: (x.count("."), x)):
            module = types.ModuleType(name)
            module.__path__ = []
            module.__package__ = name

            def java_class(attr, prefix=name, target=module):
                binary_name = prefix + "." + attr
                if binary_name not in classes:
                    raise AttributeError(binary_name)
                cls = jpype.JClass(binary_name)
                setattr(target, attr, cls)
                return cls

            module.__getattr__ = java_class
            sys.modules[name] = module
            parent, _, part = name.rpartition(".")
            if parent:
                setattr(sys.modules[parent], part, module)
        # py-tetrad uses import <class> as an alternate syntax in TetradSearch.
        name = "edu.cmu.tetrad.graph.GraphSaveLoadUtils"
        sys.modules[name] = jpype.JClass(name)
        sys.modules["edu.cmu.tetrad.graph"].GraphSaveLoadUtils = sys.modules[name]

    jpype.onJVMStart(expose)
