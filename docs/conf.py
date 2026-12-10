import re

project = "ostrich"
extensions = ["sphinx.ext.autodoc", "sphinx.ext.viewcode"]
html_theme = "alabaster"
# the name in the browser tab, _templates/layout.html shows only it, without the page title in front
html_title = "ostrich docs"
html_show_copyright = False
# no "Page source" link in the footer
html_show_sourcelink = False

html_static_path = ["_static"]
html_favicon = "_static/favicon.svg"
# linked with a hash of its content (?v=...), so the browser loads it again after every change
html_css_files = ["sidebar.css"]
# wider than the defaults (220px and 940px), so the section names fit at the size of the text,
# with the 20px padding of the sidebar on each side (sidebar.css)
# show_powered_by: no "Powered by Sphinx & Alabaster" in the footer
html_theme_options = {"sidebar_width": "300px", "page_width": "1040px", "show_powered_by": False}

# contents.rst lists the pages, the sidebar shows them with their sections on every page, see _templates/contents.html
# the docs still open on index.rst (index.html), the Getting started page
root_doc = "contents"
# pages and their sections are numbered by the toctree of contents.rst (:numbered: 2, so 1.2 but no 1.2.1),
# written 1.2 and not 1.2. (the default)
html_secnumber_suffix = " "
templates_path = ["_templates"]
html_sidebars = {"**": ["contents.html"]}


def _sidebar_without_numbers(app, pagename, templatename, context, doctree):
    # the numbers are only for the headings of the pages, the sidebar shows the names alone:
    # toctree() writes them inside each link, <a href="#what-is-it">1.1 What is it?</a>, so they are cut from its html
    toctree = context.get("toctree")
    if toctree is None:
        return

    def toctree_without_numbers(**options):
        return re.sub(r"(<a [^>]*>)[\d.]+ ", r"\1", toctree(**options))

    context["toctree"] = toctree_without_numbers


def setup(app):
    app.connect("html-page-context", _sidebar_without_numbers)
