import os
import sys

# Package path
sys.path.insert(0, os.path.abspath(os.path.join('..', '..')))

# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'AerobotQrSearch Node'
copyright = '2025, AurunChill (Mikhail Sokolov)'
author = 'AurunChill (Mikhail Sokolov)'
release = '0.1.0 (alpha)'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.viewcode',
    'sphinx.ext.napoleon',  # for Google/NumPy style docstrings
    'sphinx_autodoc_typehints',
    'sphinx.ext.autosummary'
]

templates_path = ['_templates']
exclude_patterns = []

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']

autosummary_generate = True
autodoc_default_options = {
    'members': True,
    'show-inheritance': True,
    'exclude-members': '__dict__,__weakref__'
}

# Custom function to filter out dataclass field duplicates
def skip_dataclass_fields(app, what, name, obj, skip, options):
    """Skip dataclass fields that are already documented in docstring."""
    if what == "attribute" and hasattr(obj, '__dataclass_fields__'):
        # Skip if this attribute is a dataclass field and has no docstring
        if name in obj.__dataclass_fields__ and not getattr(obj, '__doc__', None):
            return True
    return skip

def setup(app):
    app.connect('autodoc-skip-member', skip_dataclass_fields)


napoleon_use_ivar = False
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_include_init_with_doc = False

# Mock imports for autodoc
autodoc_mock_imports = [
    'rclpy', 'geometry_msgs', 'sensor_msgs', 'std_msgs', 
    'nav_msgs', 'mavros_msgs', 'cv_bridge', 'tf2_ros',
    'cv2', 'numpy', 'shapely', 'matplotlib', 'scipy'
]