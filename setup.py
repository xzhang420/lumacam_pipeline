"""Build entry point; sanitize only copied source-distribution notebooks."""
from pathlib import Path
import sys
from setuptools import setup
from setuptools.command.sdist import sdist


class CleanSourceDistribution(sdist):
    def make_release_tree(self,base_dir,files):
        sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
        from lumacam_pipeline.portable_bundle import sanitized_notebook,collect_source_files
        root=Path(__file__).resolve().parent
        allowed={path.relative_to(root).as_posix() for path in collect_source_files(root)}
        files=[name for name in files if not name.startswith('examples/') or name in allowed]
        super().make_release_tree(base_dir,files)
        for notebook in Path(base_dir).glob('*.ipynb'):
            payload=sanitized_notebook(notebook.read_bytes())
            # setuptools may create hard links: detach the copy before writing.
            notebook.unlink();notebook.write_bytes(payload)


setup(cmdclass={'sdist':CleanSourceDistribution})
